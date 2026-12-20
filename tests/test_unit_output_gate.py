from __future__ import annotations

import pytest

from hipengine.benchmark.output_gate import (
    DEFAULT_EOT_TOKEN_ID,
    DEFAULT_MAX_DAMAGED_ALLOWANCE,
    DEFAULT_USABLE_LENGTH_FLOOR_RATIO,
    SPECIAL_RUN_MIN,
    SPECIAL_TOKEN_MIN,
    evaluate_output_gate,
    request_output_stats,
    summarize_output_arm,
    validate_output_row,
)


def test_short_special_runs_and_non_special_repeats_are_not_damaged() -> None:
    normal = [11, 22, DEFAULT_EOT_TOKEN_ID, DEFAULT_EOT_TOKEN_ID, 33]
    stats = request_output_stats(normal)
    assert stats["damaged"] is False
    assert stats["usable_length"] == len(normal)
    assert stats["damage_start"] is None

    triple_special = [7, 200001, 200001, 200001, 8]
    assert request_output_stats(triple_special)["damaged"] is False

    long_normal_run = [5] * (SPECIAL_RUN_MIN + 5)
    assert request_output_stats(long_normal_run)["damaged"] is False

    alternating_specials = [200001, 200002] * 20
    assert request_output_stats(alternating_specials)["damaged"] is False


def test_32_identical_special_tokens_are_damaged_and_usable_length_stops_before_run() -> None:
    prefix = [1, 2, 3, 4]
    damaged = prefix + [SPECIAL_TOKEN_MIN] * SPECIAL_RUN_MIN + [9, 10]
    stats = request_output_stats(damaged)
    assert stats["damaged"] is True
    assert stats["usable_length"] == len(prefix)
    assert stats["output_length"] == len(damaged)
    assert stats["damage_start"] == len(prefix)
    assert stats["damage_run_length"] == SPECIAL_RUN_MIN
    assert stats["damage_token_id"] == SPECIAL_TOKEN_MIN

    below_threshold = prefix + [SPECIAL_TOKEN_MIN] * (SPECIAL_RUN_MIN - 1)
    assert request_output_stats(below_threshold)["damaged"] is False


def test_eot_is_special_below_the_numeric_threshold() -> None:
    custom_eot = 17
    tokens = [4, 5, custom_eot, custom_eot, custom_eot]
    assert request_output_stats(tokens, eot_token_id=custom_eot)["damaged"] is False
    damaged = [4, 5] + [custom_eot] * SPECIAL_RUN_MIN
    stats = request_output_stats(damaged, eot_token_id=custom_eot)
    assert stats["damaged"] is True
    assert stats["usable_length"] == 2
    assert stats["damage_token_id"] == custom_eot


def test_output_row_validation_rejects_bad_status_ids_and_lengths() -> None:
    assert validate_output_row(status_ok=True, token_ids=[1, 2], output_tokens=2) == [1, 2]
    with pytest.raises(ValueError, match="status"):
        validate_output_row(status_ok=False, token_ids=[1])
    with pytest.raises(ValueError, match="non-negative"):
        validate_output_row(status_ok=True, token_ids=[1, -2])
    with pytest.raises(ValueError, match="non-negative"):
        validate_output_row(status_ok=True, token_ids=[1, True])
    with pytest.raises(ValueError, match="non-negative"):
        validate_output_row(status_ok=True, token_ids=[1, 2.0])
    with pytest.raises(ValueError, match="length"):
        validate_output_row(status_ok=True, token_ids=[1, 2], output_tokens=3)


def test_output_gate_fails_single_user_damage_and_allows_short_reference_arm() -> None:
    candidate = {
        "a": [1, 2] + [SPECIAL_TOKEN_MIN] * SPECIAL_RUN_MIN,
        "b": [3, 4, 5],
    }
    reference = {
        "a": [1, 2, 3, 4],
        "b": [3, 4, 5],
    }
    gate = evaluate_output_gate(
        candidate,
        reference_rows=reference,
        load=1,
    )
    assert gate["candidate"]["damaged_count"] == 1
    assert gate["checks"]["damaged_count_ok"] is True
    assert gate["checks"]["one_user_damage_ok"] is False
    assert gate["passed"] is False


def test_output_gate_compares_against_load_matched_reference_and_usable_drop() -> None:
    # A stock arm may legitimately stop early at high concurrency. The floor
    # is relative to that same-box arm, not the requested max_tokens.
    reference = {"a": [1] * 100, "b": [1] * 80}
    candidate = {"a": [2] * 90, "b": [2] * 72}
    passing = evaluate_output_gate(
        candidate,
        reference_rows=reference,
        load=8,
    )
    assert passing["reference"]["mean_usable_length"] == 90.0
    assert passing["candidate"]["mean_usable_length"] == 81.0
    assert passing["usable_length_floor"] == pytest.approx(
        DEFAULT_USABLE_LENGTH_FLOOR_RATIO * 90.0
    )
    assert passing["checks"]["usable_length_ok"] is True
    assert passing["passed"] is True

    dropped = evaluate_output_gate(
        {"a": [2] * 50, "b": [2] * 50},
        reference_rows=reference,
        load=8,
    )
    assert dropped["checks"]["usable_length_ok"] is False
    assert dropped["passed"] is False


def test_output_gate_damaged_allowance_is_reference_plus_two_at_wide_load() -> None:
    reference = {"a": [1] * 40, "b": [1] * 40, "c": [1] * 40}
    one_damaged = {
        "a": [1] * 40 + [SPECIAL_TOKEN_MIN] * SPECIAL_RUN_MIN,
        "b": [1] * 40,
        "c": [1] * 40,
    }
    assert evaluate_output_gate(
        one_damaged,
        reference_rows=reference,
        load=16,
    )["passed"] is True
    three_damaged = {
        key: [1] * 40 + [SPECIAL_TOKEN_MIN] * SPECIAL_RUN_MIN
        for key in reference
    }
    gate = evaluate_output_gate(
        three_damaged,
        reference_rows=reference,
        load=16,
    )
    assert gate["damaged_count_allowance"] == DEFAULT_MAX_DAMAGED_ALLOWANCE
    assert gate["checks"]["damaged_count_ok"] is False
    assert gate["passed"] is False


def test_output_gate_without_reference_records_unavailable_usable_check() -> None:
    gate = evaluate_output_gate(
        {"a": [1, 2, 3], "b": [4, 5, 6]},
        load=8,
    )
    assert gate["reference"] is None
    assert gate["reference_mode"] == "zero_damage_stock_assumption_no_usable_reference"
    assert gate["checks"]["usable_length_ok"] is None
    assert gate["passed"] is True

    damaged = evaluate_output_gate(
        {"a": [1] * 10 + [SPECIAL_TOKEN_MIN] * SPECIAL_RUN_MIN},
        load=8,
    )
    assert damaged["checks"]["damaged_count_ok"] is True
    assert damaged["checks"]["one_user_damage_ok"] is True

    too_many = evaluate_output_gate(
        {
            str(index): [1] * 10 + [SPECIAL_TOKEN_MIN] * SPECIAL_RUN_MIN
            for index in range(DEFAULT_MAX_DAMAGED_ALLOWANCE + 1)
        },
        load=8,
    )
    assert too_many["checks"]["damaged_count_ok"] is False
    assert too_many["passed"] is False


def test_output_gate_rejects_mismatched_reference_request_ids() -> None:
    with pytest.raises(ValueError, match="request IDs differ"):
        evaluate_output_gate(
            {"a": [1, 2]},
            reference_rows={"b": [1, 2]},
            load=1,
        )


def test_summarize_output_arm_preserves_per_request_usable_lengths() -> None:
    summary = summarize_output_arm([[1, 2], [3] * 10])
    assert summary["request_count"] == 2
    assert summary["damaged_count"] == 0
    assert summary["mean_usable_length"] == 6.0
    assert summary["usable_lengths"] == {"0": 2, "1": 10}
