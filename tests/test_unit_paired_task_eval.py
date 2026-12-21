from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from hipengine.benchmark import paired_task_eval as pte


def test_wilson_intervals_and_mcnemar_exact_p_value():
    low, high = pte.wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775328, rel=1e-4)
    low, high = pte.wilson_interval(10, 10)
    assert low == pytest.approx(0.7224672, rel=1e-4)
    assert high == 1.0
    with pytest.raises(ValueError):
        pte.wilson_interval(0, 0)
    with pytest.raises(ValueError):
        pte.wilson_interval(11, 10)

    assert pte.mcnemar_exact_p_value(0, 0) == 1.0
    assert pte.mcnemar_exact_p_value(2, 0) == pytest.approx(0.5)
    assert pte.mcnemar_exact_p_value(4, 2) == pytest.approx(0.6875)
    assert pte.mcnemar_exact_p_value(10, 0) == pytest.approx(2 / 1024)
    with pytest.raises(ValueError):
        pte.mcnemar_exact_p_value(-1, 0)


def test_paired_difference_stats_matches_dogfood_example():
    candidate = [True] * 20 + [False] * 6
    reference = [True] * 18 + [False] * 8
    # Force exactly four candidate-only and two reference-only discordant rows.
    candidate = [False] * 26
    reference = [False] * 26
    for index in (0, 1, 2, 3):
        candidate[index] = True
    for index in (4, 5):
        reference[index] = True
    for index in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17):
        candidate[index] = reference[index] = True
    stats = pte.paired_difference_stats(candidate, reference)
    assert stats["n"] == 26
    assert stats["candidate_only_pass"] == 4
    assert stats["reference_only_pass"] == 2
    assert stats["candidate_minus_reference"] == pytest.approx(2 / 26)
    assert stats["mcnemar_exact_p"] == pytest.approx(0.6875)
    assert stats["ci95"][0] == pytest.approx(-0.1053, abs=1e-3)
    assert stats["ci95"][1] == pytest.approx(0.2591, abs=1e-3)
    assert stats["significant_95"] is False

    empty = pte.paired_difference_stats([], [])
    assert empty["n"] == 0
    assert empty["candidate_minus_reference"] is None
    assert empty["mcnemar_exact_p"] == 1.0
    with pytest.raises(ValueError):
        pte.paired_difference_stats([True], [True, False])
    with pytest.raises(ValueError):
        pte.paired_difference_stats([1], [True])


def test_compare_task_eval_paired_categories_timeouts_and_ratios():
    rows = [
        {"id": "m1", "category": "math", "candidate_pass": True, "reference_pass": True,
         "candidate_tokens": 100, "reference_tokens": 50, "candidate_seconds": 10.0,
         "reference_seconds": 5.0},
        {"id": "m2", "category": "math", "candidate_pass": True, "reference_pass": False,
         "candidate_tokens": 200, "reference_tokens": 100, "candidate_seconds": 20.0,
         "reference_seconds": 10.0},
        {"id": "m3", "category": "math", "candidate_pass": False, "reference_pass": True,
         "candidate_tokens": 300, "reference_tokens": 150, "candidate_seconds": 30.0,
         "reference_seconds": 15.0},
        {"id": "t1", "category": "tool", "candidate_pass": True, "reference_pass": True,
         "candidate_tokens": 40, "reference_tokens": 80, "candidate_seconds": 2.0,
         "reference_seconds": 4.0},
        {"id": "t2", "category": "tool", "candidate_pass": False, "reference_pass": False,
         "candidate_timeout": True, "candidate_tokens": 1000, "reference_tokens": 90,
         "candidate_seconds": 60.0, "reference_seconds": 3.0},
    ]
    report = pte.compare_task_eval(rows, candidate_label="q4_k_m", reference_label="q4_k_s")
    assert report["kind"] == pte.KIND
    assert report["rows"] == 5
    assert report["scored_rows"] == 4
    assert report["arms"]["q4_k_m"]["answered_passes"] == 3
    assert report["arms"]["q4_k_m"]["answered_rows"] == 4
    assert report["arms"]["q4_k_m"]["timeouts"] == 1
    assert report["arms"]["q4_k_s"]["timeouts"] == 0
    assert report["timeouts"] == {"candidate": 1, "reference": 0, "both": 0, "candidate_only": 1, "reference_only": 0}
    paired = report["paired"]
    assert paired["n"] == 4
    assert paired["candidate_only_pass"] == 1
    assert paired["reference_only_pass"] == 1
    assert paired["candidate_minus_reference"] == 0.0
    assert paired["mcnemar_exact_p"] == 1.0
    assert report["token_ratio"]["rows"] == 4
    assert report["token_ratio"]["median"] == pytest.approx(2.0)
    assert report["token_ratio"]["total_ratio"] == pytest.approx((100 + 200 + 300 + 40) / (50 + 100 + 150 + 80))
    assert report["time_ratio"]["median"] == pytest.approx(2.0)
    assert report["decode_tok_s_median"]["q4_k_m"] == pytest.approx(10.0)
    assert report["decode_tok_s_median"]["q4_k_s"] == pytest.approx(10.0)
    assert report["by_category"]["math"]["scored_rows"] == 3
    assert report["by_category"]["tool"]["scored_rows"] == 1
    assert report["by_category"]["tool"]["timeouts"]["candidate"] == 1
    assert any("timeout rows" in warning for warning in report["warnings"])


def test_compare_task_eval_strict_group_field_and_validation():
    base = {"id": "r1", "category": "math", "candidate_pass": True, "reference_pass": False}
    with pytest.raises(ValueError):
        pte.compare_task_eval([],)
    with pytest.raises(ValueError):
        pte.compare_task_eval([{"id": "r1", "candidate_pass": True, "reference_pass": False}])
    with pytest.raises(ValueError):
        pte.compare_task_eval([{"id": "r1", "category": "", "candidate_pass": True, "reference_pass": False}])
    with pytest.raises(ValueError):
        pte.compare_task_eval([base, {**base, "id": "r1"}])
    with pytest.raises(ValueError):
        pte.compare_task_eval([{**base, "candidate_pass": 1}])
    with pytest.raises(ValueError):
        pte.compare_task_eval([{**base, "candidate_timeout": True}])
    with pytest.raises(ValueError):
        pte.compare_task_eval([{**base, "candidate_tokens": -1}])
    with pytest.raises(ValueError):
        pte.compare_task_eval([base], candidate_label="same", reference_label="same")
    with pytest.raises(ValueError):
        pte.compare_task_eval([base], group_by="missing")


def test_reference_noise_report_and_cli(tmp_path):
    a = [
        {"id": "1", "pass": True},
        {"id": "2", "pass": True},
        {"id": "3", "pass": False},
        {"id": "4", "pass": True},
    ]
    b = [
        {"id": "1", "pass": True},
        {"id": "2", "pass": False},
        {"id": "3", "pass": True},
        {"id": "4", "pass": True},
    ]
    noise = pte.reference_noise_report(a, b)
    assert noise["kind"] == pte.NOISE_KIND
    assert noise["rows"] == 4
    assert noise["flip_count"] == 2
    assert noise["flip_rate"] == 0.5
    assert noise["flipped_rows"] == ["2", "3"]
    assert noise["paired"]["candidate_only_pass"] == 1
    assert noise["paired"]["reference_only_pass"] == 1
    with pytest.raises(ValueError):
        pte.reference_noise_report(a, b[:3])
    with pytest.raises(ValueError):
        pte.reference_noise_report([{"id": "1", "pass": 1}], b)

    script = Path(__file__).resolve().parents[1] / "scripts" / "paired_task_eval.py"
    spec = importlib.util.spec_from_file_location("paired_task_eval_cli", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    rows = [
        {"id": "m1", "category": "math", "candidate_pass": True, "reference_pass": False,
         "candidate_tokens": 100, "reference_tokens": 50},
        {"id": "m2", "category": "math", "candidate_pass": False, "reference_pass": True,
         "candidate_tokens": 50, "reference_tokens": 100},
    ]
    input_path = tmp_path / "rows.jsonl"
    input_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    output = tmp_path / "report.json"
    assert module.main(
        ["compare", "--input", str(input_path), "--candidate-label", "a",
         "--reference-label", "b", "--output", str(output)]
    ) == 0
    report = json.loads(output.read_text())
    assert report["paired"]["n"] == 2
    assert report["token_ratio"]["median"] == pytest.approx(1.25)

    a_path = tmp_path / "a.jsonl"
    b_path = tmp_path / "b.jsonl"
    a_path.write_text("\n".join(json.dumps(row) for row in a) + "\n")
    b_path.write_text("\n".join(json.dumps(row) for row in b) + "\n")
    noise_out = tmp_path / "noise.json"
    assert module.main(
        ["noise", "--input-a", str(a_path), "--input-b", str(b_path), "--output", str(noise_out)]
    ) == 0
    assert json.loads(noise_out.read_text())["flip_count"] == 2
