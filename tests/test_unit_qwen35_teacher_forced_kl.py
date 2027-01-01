"""Unit tests for the teacher-forced KL / top-1 screen.

These tests exercise only the host-side math (no HIP/ROCm, no GPU), so they run
on no-ROCm CI/publish runners.  The GPU harness in
``scripts/qwen35_batch_teacher_forced_kl.py`` guards on ``libamdhip64.so`` and is
validated separately on RX 7900 XTX.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.qwen35_batch_teacher_forced_kl import (
    kl_divergence_from_logits,
    summarize_metrics,
    top1_from_logits,
)


def test_kl_identical_logits_is_zero():
    logits = np.array([0.3, -1.2, 4.5, 2.1], dtype=np.float32)
    assert kl_divergence_from_logits(logits, logits) == 0.0


def test_kl_is_nonnegative_and_offset_invariant():
    p = np.array([1.0, 2.0, 3.0])
    q = np.array([0.5, 0.1, -2.0])
    kl = kl_divergence_from_logits(p, q)
    assert kl >= 0.0
    # Softmax is invariant to a constant logit offset, so KL must be too.
    kl_shifted = kl_divergence_from_logits(p + 7.0, q - 3.0)
    assert math.isclose(kl, kl_shifted, rel_tol=1e-9, abs_tol=1e-12)


def test_kl_matches_hand_computed_value():
    # P = softmax([0, 0]) = [0.5, 0.5]; Q = softmax([0, ln 3]) = [0.25, 0.75].
    # KL(P||Q) = 0.5*ln(0.5/0.25) + 0.5*ln(0.5/0.75) = 0.5*ln2 + 0.5*ln(2/3).
    p_logits = np.array([0.0, 0.0])
    q_logits = np.array([0.0, math.log(3.0)])
    expected = 0.5 * math.log(2.0) + 0.5 * math.log(2.0 / 3.0)
    assert math.isclose(kl_divergence_from_logits(p_logits, q_logits), expected, rel_tol=1e-12, abs_tol=1e-12)


def test_top1_from_logits():
    assert top1_from_logits(np.array([0.1, 9.0, -3.0, 2.0])) == 1
    assert top1_from_logits(np.array([5.0, 1.0, 1.0])) == 0


def test_summary_identifies_a_clean_screen():
    records = [{"row": r, "step": s, "kl": 0.01, "top1_match": True} for r in range(2) for s in range(8)]
    summary = summarize_metrics(records, kl_threshold=0.05, top1_threshold=0.90)
    assert summary["status"] == "screen" and "passed" not in summary
    assert summary["legacy_failures"] == []
    assert summary["n"] == 16
    assert math.isclose(summary["mean_kl"], 0.01, abs_tol=1e-12)
    assert summary["top1_fraction"] == 1.0
    assert set(summary["per_row"].keys()) == {"0", "1"}


def test_summary_reports_low_top1_even_with_low_kl():
    records = []
    for s in range(10):
        records.append({"row": 0, "step": s, "kl": 0.001, "top1_match": s % 2 == 0})
    summary = summarize_metrics(records, kl_threshold=0.05, top1_threshold=0.90)
    assert summary["status"] == "screen" and summary["legacy_failures"] == ["top1_fraction"]
    assert math.isclose(summary["top1_fraction"], 0.5, abs_tol=1e-12)


def test_summary_reports_high_mean_kl_even_with_perfect_top1():
    records = [{"row": 0, "step": s, "kl": 0.2, "top1_match": True} for s in range(10)]
    summary = summarize_metrics(records, kl_threshold=0.05, top1_threshold=0.90)
    assert summary["status"] == "screen" and summary["legacy_failures"] == ["mean_kl"]


def test_summary_empty_records():
    summary = summarize_metrics([], kl_threshold=0.05, top1_threshold=0.90)
    assert summary["status"] == "failed"
    assert summary["n"] == 0


def test_bad_logits_do_not_make_a_screen():
    for candidate in (np.array([0.]), np.array([0., np.nan])):
        with pytest.raises(ValueError):
            kl_divergence_from_logits(np.zeros(2), candidate)
    result = summarize_metrics([{"row": 0, "step": 0, "kl": np.inf, "top1_match": True}],
                               kl_threshold=0.05, top1_threshold=0.90)
    assert result["status"] == "failed"


def test_summary_reports_position_buckets_by_decode_step():
    records = [
        {"row": 0, "step": step, "kl": 0.01 if step < 16 else 0.2,
         "top1_match": True}
        for step in range(20)
    ]
    summary = summarize_metrics(records, kl_threshold=0.05, top1_threshold=0.90)
    assert summary["position_buckets"]["0-16"]["rows"] == 16
    assert summary["position_buckets"]["16-64"]["rows"] == 4
    assert summary["position_buckets"]["0-16"]["mean_kl"] == pytest.approx(0.01)
    assert summary["position_buckets"]["16-64"]["mean_kl"] == pytest.approx(0.2)
    assert summary["position_buckets_definition"][-1]["label"] == "512+"
