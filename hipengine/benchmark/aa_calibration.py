"""Reusable A/A-calibrated keep rule and memory-placement pads.

Small-shape microbenchmarks on gfx11 are sensitive to where their device
buffers land as well as run-to-run clock and ordering drift.  This module
provides the reusable pieces for judging a candidate against an incumbent:

* :func:`random_placement_pad` allocates a deterministic random-sized device
  pad before a harness allocates its buffers, so a placement group's buffers
  land at a different address;
* :func:`aa_floor` / :func:`aa_floor_from_medians` turn A/A (incumbent against
  itself) measurements into a conservative multiplicative noise floor:
  ``max(min_floor, 2 * worst |gain - 1|)``;
* :func:`speed_gate`, :func:`confirmation_gate` and
  :func:`calibrated_keep_rule` implement the staged keep rule: a median-of-3
  (or lower-median-of-6) speed gain above the floor with agreement across
  runs, followed by a fresh confirmation set.

A gain is always ``baseline_time / candidate_time``: greater than 1 means the
candidate is faster.  Timings are positive milliseconds or seconds; only the
ratio matters.
"""

from __future__ import annotations

import math
import random
import statistics
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

DEFAULT_MIN_FLOOR = 0.0
DEFAULT_PLACEMENTS = 4
DEFAULT_CONFIRM_RUNS = 3
DEFAULT_PAD_MAX_BYTES = 1 << 26
DEFAULT_SEED = 20261221
PAD_ALIGNMENT = 4096


def _positive_finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def speed_gain(baseline_time: float, candidate_time: float) -> float:
    """Return the speed ratio ``baseline_time / candidate_time``."""

    baseline = _positive_finite(baseline_time, "baseline_time")
    candidate = _positive_finite(candidate_time, "candidate_time")
    return baseline / candidate


def aa_floor(
    gains: Sequence[float],
    *,
    min_floor: float = DEFAULT_MIN_FLOOR,
) -> dict[str, Any]:
    """Derive the multiplicative floor from A/A speed ratios.

    ``floor = max(min_floor, 2 * max(|gain - 1|))``.  An A/A judgement is the
    ratio of two measurements of the same arm; a perfectly quiet harness reads
    1.0 and only the minimum floor applies.
    """

    values = [_positive_finite(value, "A/A gain") for value in gains]
    if not values:
        raise ValueError("at least one A/A gain is required")
    minimum = float(min_floor)
    if not math.isfinite(minimum) or minimum < 0.0:
        raise ValueError("min_floor must be a finite non-negative number")
    deviations = [abs(value - 1.0) for value in values]
    worst = max(deviations)
    floor = max(minimum, 2.0 * worst)
    return {
        "aa_gains": values,
        "worst_abs_deviation": worst,
        "floor": floor,
        "min_floor": minimum,
        "runs": len(values),
    }


def aa_floor_from_medians(
    medians: Sequence[float],
    *,
    min_floor: float = DEFAULT_MIN_FLOOR,
) -> dict[str, Any]:
    """Derive the floor from the spread of one arm's placement medians.

    Each placement median is normalized to the median of all placements, and
    the resulting ratios are passed through :func:`aa_floor`.
    """

    values = [_positive_finite(value, "placement median") for value in medians]
    if len(values) < 2:
        raise ValueError("at least two placement medians are required")
    reference = statistics.median(values)
    gains = [reference / value for value in values]
    result = aa_floor(gains, min_floor=min_floor)
    result.update(
        {
            "placement_medians": values,
            "reference_ms": reference,
        }
    )
    return result


def paired_aa_gains(
    primary_times: Sequence[float],
    repeat_times: Sequence[float],
) -> list[float]:
    """Return speed ratios for paired measurements of the same arm."""

    if len(primary_times) != len(repeat_times):
        raise ValueError("paired A/A timings must have the same length")
    if not primary_times:
        raise ValueError("paired A/A timings must not be empty")
    return [
        speed_gain(primary, repeat)
        for primary, repeat in zip(primary_times, repeat_times)
    ]


def placement_pad_bytes(
    index: int,
    *,
    seed: int = DEFAULT_SEED,
    max_bytes: int = DEFAULT_PAD_MAX_BYTES,
    min_bytes: int = 0,
) -> int:
    """Choose a deterministic random pad size for placement group ``index``.

    The pad is page-aligned when possible and always between ``min_bytes`` and
    ``max_bytes``.  A zero ``max_bytes`` disables the pad and returns zero.
    """

    if int(index) < 0:
        raise ValueError("placement index must be non-negative")
    maximum = int(max_bytes)
    minimum = int(min_bytes)
    if maximum < 0 or minimum < 0:
        raise ValueError("pad sizes must be non-negative")
    if minimum > maximum:
        raise ValueError("min_bytes must not exceed max_bytes")
    if maximum == 0:
        if minimum:
            raise ValueError("min_bytes must be zero when max_bytes is zero")
        return 0
    if maximum < PAD_ALIGNMENT:
        return maximum
    low_pages = max(1, (minimum + PAD_ALIGNMENT - 1) // PAD_ALIGNMENT)
    high_pages = maximum // PAD_ALIGNMENT
    if low_pages > high_pages:
        return maximum
    rng = random.Random(f"{int(seed)}:{int(index)}")
    return rng.randrange(low_pages, high_pages + 1) * PAD_ALIGNMENT


@dataclass(frozen=True)
class PlacementPad:
    """One allocated placement pad; ``ptr`` is ``None`` when disabled."""

    index: int
    seed: int
    nbytes: int
    ptr: int | None


@contextmanager
def random_placement_pad(
    runtime: Any = None,
    *,
    index: int = 0,
    seed: int = DEFAULT_SEED,
    max_bytes: int = DEFAULT_PAD_MAX_BYTES,
    min_bytes: int = 0,
) -> Iterator[PlacementPad]:
    """Allocate a random device pad for one placement group, then free it."""

    nbytes = placement_pad_bytes(
        index, seed=seed, max_bytes=max_bytes, min_bytes=min_bytes
    )
    if nbytes == 0:
        yield PlacementPad(index=int(index), seed=int(seed), nbytes=0, ptr=None)
        return
    from hipengine.core.memory import free, malloc

    buffer = malloc(nbytes, runtime=runtime)
    try:
        yield PlacementPad(
            index=int(index),
            seed=int(seed),
            nbytes=int(buffer.nbytes),
            ptr=int(buffer.ptr),
        )
    finally:
        free(buffer, runtime=runtime)


def speed_gate(
    run_gains: Sequence[float],
    *,
    floor: float,
    min_runs: int = 3,
    max_runs: int = 6,
) -> dict[str, Any]:
    """Apply the staged median speed gate to candidate speed ratios."""

    if int(min_runs) < 1 or int(max_runs) < int(min_runs):
        raise ValueError("speed gate requires 1 <= min_runs <= max_runs")
    values = [_positive_finite(value, "speed gain") for value in run_gains]
    if len(values) < int(min_runs):
        raise ValueError(
            f"speed gate requires at least {int(min_runs)} runs, got {len(values)}"
        )
    minimum = float(floor)
    if not math.isfinite(minimum) or minimum < 0.0:
        raise ValueError("floor must be a finite non-negative number")
    threshold = 1.0 + minimum
    ordered = sorted(values)
    lower_median = ordered[(len(values) - 1) // 2]
    median = statistics.median(values)
    above_one = sum(value > 1.0 for value in values)
    if len(values) < int(max_runs):
        if lower_median > threshold and above_one == len(values):
            status = "pass"
        elif lower_median > threshold:
            status = "needs_extra_runs"
        else:
            status = "reject"
        required_above_one = len(values)
    else:
        required_above_one = len(values) - 1
        status = (
            "pass"
            if lower_median > threshold and above_one >= required_above_one
            else "reject"
        )
    return {
        "status": status,
        "floor": minimum,
        "threshold": threshold,
        "runs": len(values),
        "run_gains": values,
        "lower_median": lower_median,
        "median": median,
        "above_one": above_one,
        "required_above_one": required_above_one,
        "min_runs": int(min_runs),
        "max_runs": int(max_runs),
    }


def confirmation_gate(
    confirmation_gains: Sequence[float],
    *,
    floor: float,
    speed_gains: Sequence[float] = (),
    min_runs: int = 3,
) -> dict[str, Any]:
    """Apply the fresh-confirmation rule to a candidate's speed ratios."""

    values = [_positive_finite(value, "confirmation gain") for value in confirmation_gains]
    if len(values) < int(min_runs):
        raise ValueError(
            f"confirmation requires at least {int(min_runs)} runs, got {len(values)}"
        )
    minimum = float(floor)
    if not math.isfinite(minimum) or minimum < 0.0:
        raise ValueError("floor must be a finite non-negative number")
    threshold = 1.0 + minimum / 2.0
    median = statistics.median(values)
    combined = [
        _positive_finite(value, "speed gain") for value in speed_gains
    ] + values
    above_one = sum(value > 1.0 for value in combined)
    allowed_at_or_below_one = 1
    passed = (
        median > threshold
        and above_one >= len(combined) - allowed_at_or_below_one
    )
    return {
        "status": "pass" if passed else "reject",
        "floor": minimum,
        "threshold": threshold,
        "runs": len(values),
        "run_gains": values,
        "median": median,
        "combined_above_one": above_one,
        "combined_runs": len(combined),
        "max_at_or_below_one": allowed_at_or_below_one,
    }


def calibrated_keep_rule(
    speed_gains: Sequence[float],
    *,
    floor: float,
    confirmation_gains: Sequence[float] | None = None,
    min_speed_runs: int = 3,
    max_speed_runs: int = 6,
    min_confirm_runs: int = 3,
) -> dict[str, Any]:
    """Run the full staged keep rule and return its verdict."""

    speed = speed_gate(
        speed_gains,
        floor=floor,
        min_runs=min_speed_runs,
        max_runs=max_speed_runs,
    )
    result: dict[str, Any] = {
        "floor": speed["floor"],
        "speed_gate": speed,
        "confirmation_gate": None,
    }
    if speed["status"] == "needs_extra_runs":
        result.update(
            {
                "decision": "needs_extra_runs",
                "reason": "median cleared the floor but not every run agreed",
            }
        )
        return result
    if speed["status"] != "pass":
        if (1.0 < speed['lower_median'] <= speed['threshold']
                and speed['above_one'] >= speed['required_above_one']):
            result.update(decision='stack', reason='positive but unresolved; test combined against incumbent')
            return result
        result.update(
            {
                "decision": "reject",
                "reason": "speed gate did not clear the A/A floor",
            }
        )
        return result
    if confirmation_gains is None:
        result.update(
            {
                "decision": "needs_confirmation",
                "reason": "speed gate passed; fresh confirmation is required",
            }
        )
        return result
    confirmation = confirmation_gate(
        confirmation_gains,
        floor=speed["floor"],
        speed_gains=speed["run_gains"],
        min_runs=min_confirm_runs,
    )
    result["confirmation_gate"] = confirmation
    if confirmation["status"] == "pass":
        result.update(
            {
                "decision": "keep",
                "reason": "speed and fresh confirmation both cleared the floor",
            }
        )
    elif (1.0 < confirmation['median'] <= confirmation['threshold']
          and confirmation['combined_above_one'] >= confirmation['combined_runs'] - 1):
        result.update(decision='stack', reason='positive confirmation within noise; test combined against incumbent')
    else:
        result.update(
            {
                "decision": "reject",
                "reason": "fresh confirmation did not clear the floor",
            }
        )
    return result


__all__ = [
    "DEFAULT_CONFIRM_RUNS",
    "DEFAULT_MIN_FLOOR",
    "DEFAULT_PAD_MAX_BYTES",
    "DEFAULT_PLACEMENTS",
    "DEFAULT_SEED",
    "PAD_ALIGNMENT",
    "PlacementPad",
    "aa_floor",
    "aa_floor_from_medians",
    "calibrated_keep_rule",
    "confirmation_gate",
    "paired_aa_gains",
    "placement_pad_bytes",
    "random_placement_pad",
    "speed_gain",
    "speed_gate",
]
