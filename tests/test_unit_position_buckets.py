from __future__ import annotations

import pytest

from hipengine.benchmark.position_buckets import (
    DEFAULT_POSITION_BUCKETS,
    bucket_definition,
    bucket_label,
    bucketize_position_rows,
    compare_window_and_cut,
    position_bucket,
    summarize_rows,
)


def test_default_bucket_boundaries_and_definition() -> None:
    assert [item["label"] for item in bucket_definition()] == [
        "0-16", "16-64", "64-256", "256-512", "512+"
    ]
    for position, expected in (
        (0, "0-16"), (15, "0-16"), (16, "16-64"), (63, "16-64"),
        (64, "64-256"), (255, "64-256"), (256, "256-512"),
        (511, "256-512"), (512, "512+"), (100000, "512+"),
    ):
        assert position_bucket(position) == expected
    with pytest.raises(ValueError, match="non-negative"):
        position_bucket(-1)
    with pytest.raises(ValueError, match="non-negative"):
        position_bucket(True)  # bool is not an integer position


def test_bucket_definition_rejects_gaps_overlaps_and_closed_end() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        bucket_definition(((0, 16), (17, None)))
    with pytest.raises(ValueError, match="last position bucket"):
        bucket_definition(((0, 16),))
    with pytest.raises(ValueError, match="greater than start"):
        bucket_definition(((0, 0), (0, None)))
    with pytest.raises(ValueError, match="open end"):
        bucket_definition(((0, 16), (16, None), (32, 64)))


def test_summarize_rows_normalizes_fixture_names_and_bootstraps() -> None:
    rows = [
        {"position": 0, "kl_topk_nats": 0.1, "candidate_nll_nats": 2.0,
         "reference_nll_nats": 1.5, "top1_equal": True, "teacher_mass": 0.9,
         "category": "code"},
        {"position": 1, "kl_topk_nats": 0.3, "candidate_nll_nats": 3.0,
         "reference_nll_nats": 2.5, "top1_equal": False, "teacher_mass": 0.8,
         "category": "code"},
        {"position": 2, "kl": 0.2, "nll": 2.5, "reference_nll": 2.0,
         "top1_equal": True, "category": "code"},
    ]
    summary = summarize_rows(rows, bootstrap_samples=100, bootstrap_seed=7)
    assert summary["rows"] == 3
    assert summary["mean_kl"] == pytest.approx(0.2)
    assert summary["max_kl"] == pytest.approx(0.3)
    assert summary["mean_nll"] == pytest.approx(2.5)
    assert summary["mean_nll_delta"] == pytest.approx(0.5)
    assert summary["top1"]["matches"] == 2
    assert summary["top1"]["agreement_pct"] == pytest.approx(200.0 / 3.0)
    assert summary["teacher_mass_mean"] == pytest.approx(0.85)
    ci = summary["kl"]["bootstrap_ci"]
    assert ci["ci_lower"] <= ci["mean"] <= ci["ci_upper"]
    assert ci["samples"] == 100 and ci["seed"] == 7
    # Deterministic seed yields identical intervals.
    again = summarize_rows(rows, bootstrap_samples=100, bootstrap_seed=7)
    assert again["kl"]["bootstrap_ci"] == ci


def test_bucketize_position_rows_buckets_and_domains() -> None:
    rows = [
        {"sequence_id": "w", "category": "code", "position": 0, "kl": 1.0,
         "nll": 2.0, "reference_nll": 1.5, "top1_equal": True},
        {"sequence_id": "w", "category": "code", "position": 15, "kl": 3.0,
         "nll": 4.0, "reference_nll": 3.5, "top1_equal": False},
        {"sequence_id": "w", "category": "general", "position": 16, "kl": 2.0,
         "nll": 2.0, "reference_nll": 2.0, "top1_equal": True},
        {"sequence_id": "w", "category": "general", "position": 512, "kl": 4.0,
         "nll": 5.0, "reference_nll": 4.0, "top1_equal": True},
    ]
    result = bucketize_position_rows(rows, bootstrap_samples=50)
    assert result["rows"] == 4
    assert result["buckets"]["0-16"]["rows"] == 2
    assert result["buckets"]["0-16"]["mean_kl"] == pytest.approx(2.0)
    assert result["buckets"]["0-16"]["top1"]["matches"] == 1
    assert result["buckets"]["16-64"]["rows"] == 1
    assert result["buckets"]["64-256"]["rows"] == 0
    assert result["buckets"]["512+"]["rows"] == 1
    assert result["overall"]["mean_kl"] == pytest.approx(2.5)
    assert result["by_domain"]["code"]["overall"]["mean_nll_delta"] == pytest.approx(0.5)
    assert result["by_domain"]["code"]["buckets"]["0-16"]["rows"] == 2
    assert result["by_domain"]["general"]["buckets"]["16-64"]["rows"] == 1
    assert result["buckets_definition"][-1]["label"] == "512+"
    assert result["bootstrap"]["samples"] == 50

    with pytest.raises(ValueError, match="position"):
        bucketize_position_rows([{"position": -1, "kl": 0.0}])
    with pytest.raises(ValueError, match="finite"):
        bucketize_position_rows([{"position": 0, "kl": float("nan")}])


def test_empty_rows_summary_has_no_metrics() -> None:
    summary = summarize_rows([])
    assert summary["rows"] == 0
    assert summary["mean_kl"] is None
    assert summary["top1"] is None
    result = bucketize_position_rows([], bootstrap_samples=10)
    assert result["rows"] == 0
    assert all(bucket["rows"] == 0 for bucket in result["buckets"].values())


def _window_and_cut_rows():
    window = [
        {"sequence_id": "window", "category": "code", "position": position,
         "token_id": 100 + position, "kl": float(position),
         "nll": float(position + 1), "top1_equal": True}
        for position in range(8)
    ]
    cut = [
        {"sequence_id": "cut", "category": "code", "position": position,
         "token_id": 104 + position, "kl": 0.0, "nll": 1.0, "top1_equal": True}
        for position in range(4)
    ]
    return window, cut


def test_compare_window_and_cut_aligns_suffix_and_reports_delta() -> None:
    window, cut = _window_and_cut_rows()
    result = compare_window_and_cut(window, cut, bootstrap_samples=40)
    assert result["matched_tokens"] == 4
    assert result["token_ids_checked"] is True
    assert result["same_token_positions"] is True
    assert result["cut_offset"] == 4
    assert result["window_position_range"] == [0, 7]
    assert result["cut_position_range"] == [0, 3]
    assert result["matched_window_position_range"] == [4, 7]
    assert result["delta"]["overall"]["mean_kl_delta"] == pytest.approx(5.5)
    assert result["delta"]["overall"]["mean_nll_delta"] == pytest.approx(5.5)
    assert result["delta"]["buckets"]["0-16"]["rows"] == 4
    assert result["window"]["overall"]["mean_kl"] == pytest.approx(3.5)
    assert result["cut"]["overall"]["mean_kl"] == pytest.approx(0.0)

    no_tokens_window = [
        {k: v for k, v in row.items() if k != "token_id"} for row in window
    ]
    no_tokens_cut = [
        {k: v for k, v in row.items() if k != "token_id"} for row in cut
    ]
    explicit = compare_window_and_cut(
        no_tokens_window, no_tokens_cut, cut_offset=2, bootstrap_samples=20
    )
    assert explicit["cut_offset"] == 2
    assert explicit["token_ids_checked"] is False
    assert explicit["same_token_positions"] is None
    assert explicit["matched_window_position_range"] == [2, 5]
    assert explicit["delta"]["overall"]["mean_kl_delta"] == pytest.approx(3.5)

    with pytest.raises(ValueError, match="not present"):
        compare_window_and_cut(
            no_tokens_window, no_tokens_cut, cut_offset=6, bootstrap_samples=10
        )


def test_compare_window_and_cut_requires_sequence_selection_and_unique_positions() -> None:
    window, cut = _window_and_cut_rows()
    mixed = window + [
        {"sequence_id": "other", "category": "code", "position": 0,
         "kl": 1.0, "nll": 2.0, "top1_equal": True}
    ]
    with pytest.raises(ValueError, match="multiple sequences"):
        compare_window_and_cut(mixed, cut, bootstrap_samples=10)
    selected = compare_window_and_cut(
        mixed, cut, window_sequence_id="window", bootstrap_samples=10
    )
    assert selected["matched_tokens"] == 4
    duplicate = window + [dict(window[0])]
    with pytest.raises(ValueError, match="duplicate position"):
        compare_window_and_cut(duplicate, cut, bootstrap_samples=10)
    wrong_tokens = [dict(row) for row in cut]
    wrong_tokens[0]["token_id"] = 999
    with pytest.raises(ValueError, match="same tokens"):
        compare_window_and_cut(window, wrong_tokens, bootstrap_samples=10)
    unknown = [{k: v for k, v in row.items() if k != "token_id"} for row in cut]
    unchecked = compare_window_and_cut(window, unknown, bootstrap_samples=10)
    assert unchecked["token_ids_checked"] is False
    assert unchecked["same_token_positions"] is None
