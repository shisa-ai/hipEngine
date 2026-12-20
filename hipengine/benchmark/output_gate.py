"""Request-damage and usable-length diagnostics for serving output gates.

This helper is shared by the production load gate and the HTTP soak harnesses.
A request is damaged when it contains a run of at least ``SPECIAL_RUN_MIN``
identical special token IDs. Special IDs are those at or above
``SPECIAL_TOKEN_MIN`` (or the configured EOT ID, even when that ID is below the
threshold). Short special-token runs are normal and are not flagged. Usable
length is the token count before the first damaged run.

A gate compares the candidate damaged count and mean usable length against a
same-box, load-matched reference arm. When no reference arm is supplied, the
stock arm is treated as zero damaged requests for the damaged-count check and
usable-length comparison is recorded as unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SPECIAL_TOKEN_MIN = 200000
SPECIAL_RUN_MIN = 32
DEFAULT_EOT_TOKEN_ID = 200008
DEFAULT_MAX_DAMAGED_ALLOWANCE = 2
DEFAULT_USABLE_LENGTH_FLOOR_RATIO = 0.85
OUTPUT_GATE_SCHEMA_VERSION = 1


def validate_output_row(
    *,
    status_ok: bool,
    token_ids: Any,
    output_tokens: int | None = None,
) -> list[int]:
    """Validate one output row and return its token IDs as a plain list."""

    if not bool(status_ok):
        raise ValueError("output row status is not ok")
    if isinstance(token_ids, (str, bytes, bytearray)) or not isinstance(token_ids, Sequence):
        raise ValueError("output row token_ids must be a sequence of non-negative integers")
    tokens: list[int] = []
    for token in token_ids:
        if type(token) is not int or token < 0:
            raise ValueError("output row token_ids must contain only non-negative integers")
        tokens.append(token)
    if output_tokens is not None:
        if type(output_tokens) is not int or output_tokens < 0:
            raise ValueError("output row output_tokens must be a non-negative integer")
        if len(tokens) != output_tokens:
            raise ValueError(
                f"output row token_ids length {len(tokens)} != output_tokens {output_tokens}"
            )
    return tokens


def request_output_stats(
    token_ids: Sequence[int],
    *,
    special_token_min: int = SPECIAL_TOKEN_MIN,
    run_min: int = SPECIAL_RUN_MIN,
    eot_token_id: int | None = DEFAULT_EOT_TOKEN_ID,
    special_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Return damage and usable-length statistics for one generated sequence."""

    tokens = validate_output_row(status_ok=True, token_ids=token_ids)
    if type(special_token_min) is not int or special_token_min < 0:
        raise ValueError("special_token_min must be a non-negative integer")
    if type(run_min) is not int or run_min <= 0:
        raise ValueError("run_min must be a positive integer")
    if eot_token_id is not None and (type(eot_token_id) is not int or eot_token_id < 0):
        raise ValueError("eot_token_id must be a non-negative integer or None")
    explicit_specials: frozenset[int] | None = None
    if special_token_ids is not None:
        if isinstance(special_token_ids, (str, bytes, bytearray)):
            raise ValueError("special_token_ids must contain non-negative integers")
        explicit_values: list[int] = []
        for token in special_token_ids:
            if type(token) is not int or token < 0:
                raise ValueError("special_token_ids must contain non-negative integers")
            explicit_values.append(token)
        explicit_specials = frozenset(explicit_values)

    run = 0
    previous: int | None = None
    damage_start: int | None = None
    damage_run_length = 0
    damage_token_id: int | None = None
    for index, token in enumerate(tokens):
        is_special = (
            token >= special_token_min
            or (eot_token_id is not None and token == eot_token_id)
            or (explicit_specials is not None and token in explicit_specials)
        )
        if is_special:
            run = run + 1 if token == previous else 1
        else:
            run = 0
        previous = token
        if run >= run_min:
            damage_start = index - run + 1
            damage_run_length = run
            damage_token_id = token
            break
    damaged = damage_start is not None
    return {
        "damaged": damaged,
        "usable_length": int(damage_start) if damage_start is not None else len(tokens),
        "output_length": len(tokens),
        "damage_start": damage_start,
        "damage_run_length": damage_run_length if damaged else 0,
        "damage_token_id": damage_token_id,
    }


def _normalize_arm(
    rows: Mapping[str, Sequence[int]] | Sequence[Sequence[int]],
    *,
    label: str,
) -> list[tuple[str, Sequence[int]]]:
    if isinstance(rows, Mapping):
        normalized: list[tuple[str, Sequence[int]]] = []
        seen: set[str] = set()
        for key, value in rows.items():
            text_key = str(key)
            if text_key in seen:
                raise ValueError(f"{label} request IDs must be unique")
            seen.add(text_key)
            normalized.append((text_key, value))
        return normalized
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
        return [(str(index), value) for index, value in enumerate(rows)]
    raise ValueError(f"{label} rows must be a mapping or sequence of token-ID sequences")


def summarize_output_arm(
    rows: Mapping[str, Sequence[int]] | Sequence[Sequence[int]],
    *,
    special_token_min: int = SPECIAL_TOKEN_MIN,
    run_min: int = SPECIAL_RUN_MIN,
    eot_token_id: int | None = DEFAULT_EOT_TOKEN_ID,
    special_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Summarize damaged count and usable lengths for one output arm."""

    normalized = _normalize_arm(rows, label="candidate")
    requests: list[dict[str, Any]] = []
    for request_id, token_ids in normalized:
        stats = request_output_stats(
            token_ids,
            special_token_min=special_token_min,
            run_min=run_min,
            eot_token_id=eot_token_id,
            special_token_ids=special_token_ids,
        )
        requests.append({"request_id": request_id, **stats})
    usable_lengths = [int(row["usable_length"]) for row in requests]
    damaged = [row for row in requests if row["damaged"]]
    mean_usable = (
        sum(usable_lengths) / float(len(usable_lengths)) if usable_lengths else None
    )
    return {
        "request_count": len(requests),
        "damaged_count": len(damaged),
        "damaged_request_ids": [str(row["request_id"]) for row in damaged],
        "damaged_requests": damaged,
        "mean_usable_length": mean_usable,
        "min_usable_length": min(usable_lengths) if usable_lengths else None,
        "max_usable_length": max(usable_lengths) if usable_lengths else None,
        "total_usable_tokens": sum(usable_lengths),
        "total_output_tokens": sum(int(row["output_length"]) for row in requests),
        "usable_lengths": {
            str(row["request_id"]): int(row["usable_length"]) for row in requests
        },
        "requests": requests,
    }


def evaluate_output_gate(
    candidate_rows: Mapping[str, Sequence[int]] | Sequence[Sequence[int]],
    *,
    reference_rows: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | None = None,
    load: int | str = 1,
    special_token_min: int = SPECIAL_TOKEN_MIN,
    run_min: int = SPECIAL_RUN_MIN,
    eot_token_id: int | None = DEFAULT_EOT_TOKEN_ID,
    special_token_ids: Sequence[int] | None = None,
    max_damaged_allowance: int = DEFAULT_MAX_DAMAGED_ALLOWANCE,
    usable_length_floor_ratio: float = DEFAULT_USABLE_LENGTH_FLOOR_RATIO,
) -> dict[str, Any]:
    """Evaluate one output arm against a same-box reference arm.

    ``load`` is the offered user concurrency. A single-user arm fails on any
    damaged request. At wider loads, damaged requests may exceed the reference
    arm's damaged count by at most ``max_damaged_allowance``. Mean usable length
    must be at least ``usable_length_floor_ratio`` of the reference mean when a
    reference arm is supplied.
    """

    if type(max_damaged_allowance) is not int or max_damaged_allowance < 0:
        raise ValueError("max_damaged_allowance must be a non-negative integer")
    if not isinstance(usable_length_floor_ratio, (int, float)) or isinstance(
        usable_length_floor_ratio, bool
    ) or float(usable_length_floor_ratio) <= 0.0:
        raise ValueError("usable_length_floor_ratio must be positive")
    if isinstance(load, bool) or not isinstance(load, (int, str)):
        raise ValueError("load must be a positive integer or load label")
    if isinstance(load, int) and load <= 0:
        raise ValueError("load must be a positive integer or load label")
    load_text = str(load).strip().lower()
    is_one_user = load == 1 or load_text in {"1", "c1", "one", "single", "1-user", "1_user"}

    candidate = summarize_output_arm(
        candidate_rows,
        special_token_min=special_token_min,
        run_min=run_min,
        eot_token_id=eot_token_id,
        special_token_ids=special_token_ids,
    )
    reference: dict[str, Any] | None = None
    if reference_rows is not None:
        reference = summarize_output_arm(
            reference_rows,
            special_token_min=special_token_min,
            run_min=run_min,
            eot_token_id=eot_token_id,
            special_token_ids=special_token_ids,
        )
        candidate_ids = set(candidate["usable_lengths"])
        reference_ids = set(reference["usable_lengths"])
        if candidate_ids != reference_ids:
            missing = sorted(reference_ids - candidate_ids)
            extra = sorted(candidate_ids - reference_ids)
            raise ValueError(
                f"candidate/reference request IDs differ (missing={missing}, extra={extra})"
            )
        if reference["request_count"] == 0:
            raise ValueError("reference arm must contain at least one request")

    available = candidate["request_count"] > 0
    reference_damaged = reference["damaged_count"] if reference is not None else 0
    damaged_allowance = reference_damaged + max_damaged_allowance
    damaged_count_ok = bool(available and candidate["damaged_count"] <= damaged_allowance)
    one_user_damage_ok = bool(
        available and (candidate["damaged_count"] == 0 if is_one_user else True)
    )
    usable_length_floor: float | None = None
    usable_length_ok: bool | None = None
    if reference is not None:
        reference_mean = reference["mean_usable_length"]
        candidate_mean = candidate["mean_usable_length"]
        if reference_mean is None or candidate_mean is None:
            usable_length_ok = False
        else:
            usable_length_floor = float(usable_length_floor_ratio) * float(reference_mean)
            usable_length_ok = bool(float(candidate_mean) >= usable_length_floor)

    checks: dict[str, bool | None] = {
        "available": available,
        "damaged_count_ok": damaged_count_ok,
        "one_user_damage_ok": one_user_damage_ok,
        "usable_length_ok": usable_length_ok,
    }
    passed = bool(all(check is True for check in checks.values() if check is not None))
    return {
        "schema_version": OUTPUT_GATE_SCHEMA_VERSION,
        "available": available,
        "load": load,
        "one_user": is_one_user,
        "special_token_min": special_token_min,
        "run_min": run_min,
        "eot_token_id": eot_token_id,
        "max_damaged_allowance": max_damaged_allowance,
        "usable_length_floor_ratio": float(usable_length_floor_ratio),
        "damage_rule": (
            f"run of >= {run_min} identical special token IDs "
            f"(>= {special_token_min} or EOT {eot_token_id})"
        ),
        "reference_mode": (
            "load_matched_reference"
            if reference is not None
            else "zero_damage_stock_assumption_no_usable_reference"
        ),
        "candidate": candidate,
        "reference": reference,
        "damaged_count_allowance": damaged_allowance,
        "usable_length_floor": usable_length_floor,
        "checks": checks,
        "passed": passed,
    }
