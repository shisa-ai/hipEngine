import math

import pytest

from hipengine.benchmark import operator_soak as soak


def test_margin_record_normalizes_and_validates():
    record = soak.margin_record(
        "case-1", "relative_l2", 5e-4, 2e-3, shape=(4, 16), seed=7
    )
    assert record["margin"] == 0.25
    assert record["passed"] is True
    assert record["shape"] == [4, 16]
    failed = soak.margin_record("case-2", "relative_l2", 3e-3, 2e-3)
    assert failed["passed"] is False
    assert failed["margin"] == 1.5
    with pytest.raises(ValueError):
        soak.margin_record("x", "m", -1.0, 1.0)
    with pytest.raises(ValueError):
        soak.margin_record("x", "m", 1.0, 0.0)
    with pytest.raises(ValueError):
        soak.margin_record("x", "m", math.nan, 1.0)


def test_summarize_zero_failures_reports_tightest_and_tail():
    margins = [0.60, 0.70, 0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.89, 0.90]
    records = [
        soak.margin_record(f"case-{i}", "relative_l2", margin * 2e-3, 2e-3)
        for i, margin in enumerate(margins)
    ]
    result = soak.summarize_margins(
        records,
        checks_per_run=25,
        bootstrap_samples=100,
        bootstrap_seed=3,
    )
    assert result["failures"] == 0
    assert result["passed"] is True
    assert result["closest_margin"] == pytest.approx(0.90)
    assert result["closest_case_id"] == "case-9"
    assert result["method"] == "exponential_tail"
    assert result["tail"]["available"] is True
    assert result["tail"]["threshold"] == pytest.approx(0.84)
    assert result["tail"]["exceedances"] == 5
    p_check = result["per_check_failure_probability"]["point"]
    assert 0.0 <= p_check < 1.0
    p_run = result["per_run_failure_probability"]["point"]
    assert p_run == pytest.approx(-math.expm1(25 * math.log1p(-p_check)))
    assert 0.0 <= result["per_run_failure_probability"]["ci_lower"] <= p_run
    assert result["per_run_failure_probability"]["ci_upper"] >= p_run


def test_summarize_observed_failures_uses_binomial_interval():
    records = [
        soak.margin_record(f"case-{i}", "relative_l2", margin, 1.0)
        for i, margin in enumerate([0.2, 0.4, 0.6, 0.8, 1.2, 1.4])
    ]
    result = soak.summarize_margins(records, checks_per_run=5)
    assert result["failures"] == 2
    assert result["passed"] is False
    assert result["closest_margin"] == pytest.approx(1.4)
    assert result["method"] == "empirical_binomial"
    assert result["tail"]["available"] is False
    p_check = result["per_check_failure_probability"]["point"]
    assert p_check == pytest.approx(2 / 6)
    p_run = result["per_run_failure_probability"]["point"]
    assert p_run == pytest.approx(1.0 - (1.0 - 2 / 6) ** 5)
    assert result["per_check_failure_probability"]["ci_lower"] < p_check
    assert result["per_check_failure_probability"]["ci_upper"] > p_check
    assert result["per_run_failure_probability"]["ci_lower"] <= p_run
    assert result["per_run_failure_probability"]["ci_upper"] >= p_run


def test_constant_margins_fall_back_to_zero_failure_bound():
    records = [
        soak.margin_record("case", "relative_l2", 0.8, 1.0)
        for _ in range(10)
    ]
    result = soak.summarize_margins(records, checks_per_run=1)
    assert result["method"] == "zero_failure_bound"
    assert result["per_check_failure_probability"]["point"] == 0.0
    assert result["per_check_failure_probability"]["ci_upper"] > 0.0
    assert result["per_run_failure_probability"]["ci_upper"] == pytest.approx(
        result["per_check_failure_probability"]["ci_upper"]
    )


def test_summarize_is_deterministic_and_can_include_records():
    records = [
        soak.margin_record(f"case-{i}", "relative_l2", value, 1.0)
        for i, value in enumerate([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95])
    ]
    first = soak.summarize_margins(
        records, bootstrap_samples=50, bootstrap_seed=11, include_records=True
    )
    second = soak.summarize_margins(
        records, bootstrap_samples=50, bootstrap_seed=11, include_records=True
    )
    assert first == second
    assert len(first["records"]) == len(records)
    with pytest.raises(ValueError):
        soak.summarize_margins([])
    with pytest.raises(ValueError):
        soak.summarize_margins(records, checks_per_run=0)
