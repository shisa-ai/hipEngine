from __future__ import annotations

from decimal import Decimal

import pytest

from hipengine.benchmark import model_evals as me


def _record(identifier, *, passed=None, timeout=False, error=None, max_tokens=128):
    if passed is None:
        passed = not timeout
    return {
        "id": identifier,
        "eval": "gsm8k",
        "category": "math",
        "dataset_sha256": "dataset",
        "prompt_sha256": f"prompt-{identifier}",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "speculative_mtp": False,
        "pass": passed,
        "timeout": timeout,
        "error": error,
        "completion_tokens": 20,
        "prompt_tokens": 10,
        "seconds": 2.0,
    }


def test_subset_is_seeded_and_full_limit_means_all():
    rows = [{"id": str(index)} for index in range(8)]
    first = me.select_subset(rows, 3, 17)
    assert first == me.select_subset(rows, 3, 17)
    assert len(first) == 3
    assert first != me.select_subset(rows, 3, 18)
    assert me.select_subset(rows, 0, 17) == rows
    assert me.select_subset(rows, 20, 17) == rows
    with pytest.raises(ValueError):
        me.select_subset(rows, -1, 17)
    with pytest.raises(ValueError):
        me.select_subset([{"id": "x"}, {"id": "x"}], 1, 17)


def test_gpqa_options_and_final_letter_are_deterministic():
    item = me.prepare_gpqa_item(
        {
            "question": "Which option is correct?",
            "correct_answer": "right",
            "incorrect_answers": ["wrong 1", "wrong 2", "wrong 3"],
        },
        item_id="gpqa-1",
        seed=23,
    )
    assert item["id"] == "gpqa-1"
    assert item["category"] == "science"
    assert len(item["options"]) == 4
    assert set(item["options"]) == {"right", "wrong 1", "wrong 2", "wrong 3"}
    assert item["correct_letter"] in "ABCD"
    assert item["prompt"].count("Which option is correct?") == 1
    assert me.prepare_gpqa_item(
        {
            "question": "Which option is correct?",
            "correct_answer": "right",
            "incorrect_answers": ["wrong 1", "wrong 2", "wrong 3"],
        },
        item_id="gpqa-1",
        seed=23,
    ) == item

    correct = me.score_gpqa_response(item, f"reasoning\nAnswer: {item['correct_letter']}")
    assert correct["pass"] is True
    assert correct["extracted"] == item["correct_letter"]
    wrong_letter = "A" if item["correct_letter"] != "A" else "B"
    wrong = me.score_gpqa_response(item, f"Answer: {wrong_letter}")
    assert wrong["pass"] is False
    assert wrong["extracted"] == wrong_letter
    missing = me.score_gpqa_response(item, "The reasoning mentions A and B, but no final marker")
    assert missing["pass"] is False
    assert missing["extracted"] is None


def test_gsm8k_marker_and_numeric_equivalence():
    assert me.gsm8k_gold_answer("work\n#### 1,000") == Decimal("1000")
    assert me.gsm8k_gold_answer("work\n#### 0.5") == Decimal("0.5")
    assert me.score_gsm8k_response("#### 1,000", "work\n#### 1000")["pass"] is True
    assert me.score_gsm8k_response("#### 0.5", "Answer: .5")["pass"] is True
    assert me.score_gsm8k_response("#### 1,000", "#### 1001")["pass"] is False
    missing = me.score_gsm8k_response("#### 42", "The reasoning contains 40 and 2")
    assert missing["pass"] is False
    assert missing["extracted"] is None
    malformed = me.score_gsm8k_response("#### 123", "#### 1,2,3")
    assert malformed["pass"] is False
    assert malformed["extracted"] is None


class _StartsWithCat:
    def __init__(self, instruction_id):
        self.instruction_id = instruction_id
        self.kwargs = {}

    def build_description(self, **kwargs):
        self.kwargs = kwargs

    def get_instruction_args(self):
        return self.kwargs

    def check_following(self, value):
        return value.startswith("cat")


def test_ifbench_strict_and_loose_use_official_registry_contract():
    row = {
        "prompt": "Include cat",
        "instruction_id_list": ["test:starts"],
        "kwargs": [{"keyword": "cat", "unused": None}],
    }
    registry = {"test:starts": _StartsWithCat}
    strict = me.score_ifbench_response(row, "cat", registry)
    assert strict["pass_strict"] is True
    assert strict["pass_loose"] is True
    assert strict["strict_instructions"] == [True]

    loose = me.score_ifbench_response(row, "intro\ncat", registry)
    assert loose["pass_strict"] is False
    assert loose["pass_loose"] is True
    assert loose["loose_instructions"] == [True]
    empty = me.score_ifbench_response(row, "", registry)
    assert empty["pass_strict"] is False
    assert empty["pass_loose"] is False


def test_evalplus_base_plus_and_timeout_normalization():
    both = me.normalize_evalplus_result({"base_status": "pass", "plus_status": "pass"})
    assert both["pass"] is True
    assert both["base_pass"] is True
    assert both["plus_pass"] is True
    assert both["timeout"] is False

    fragile = me.normalize_evalplus_result({"base_status": "pass", "plus_status": "fail"})
    assert fragile["pass"] is False
    assert fragile["base_pass"] is True
    assert fragile["plus_pass"] is False

    timeout = me.normalize_evalplus_result({"base_status": "pass", "plus_status": "timeout"})
    assert timeout["pass"] is False
    assert timeout["timeout"] is True
    with pytest.raises(ValueError):
        me.normalize_evalplus_result({"base_status": "unknown", "plus_status": "pass"})


def test_shisa_unresolved_bounds_and_errors_stay_distinct():
    passed = me.normalize_shisa_status("PASS")
    assert passed["pass_lower"] is True and passed["pass_upper"] is True
    failed = me.normalize_shisa_status("FAIL")
    assert failed["pass_lower"] is False and failed["pass_upper"] is False
    unresolved = me.normalize_shisa_status("UNRESOLVED")
    assert unresolved["pass_lower"] is False and unresolved["pass_upper"] is True
    error = me.normalize_shisa_status("ERROR")
    assert error["pass_lower"] is False and error["pass_upper"] is False
    assert error["error"] is not None
    with pytest.raises(ValueError):
        me.normalize_shisa_status("unknown")


def test_summary_and_paired_comparison_require_matched_requests():
    candidate = [_record("1"), _record("2", passed=False), _record("3", timeout=True)]
    reference = [_record("1", passed=False), _record("2"), _record("3")]
    summary = me.summarize_records(candidate, eval_name="gsm8k", model="candidate")
    assert summary["total"] == 3
    assert summary["passed"] == 1
    assert summary["timeouts"] == 1
    assert summary["complete"] is True
    assert summary["pass_rate"] == pytest.approx(1 / 3)

    report = me.compare_records(candidate, reference, "candidate", "reference")
    assert report["metric"] == "pass"
    assert report["paired"]["n"] == 2
    assert report["paired"]["candidate_only_pass"] == 1
    assert report["paired"]["reference_only_pass"] == 1
    assert report["timeouts"]["candidate"] == 1

    with pytest.raises(ValueError):
        me.compare_records(candidate, reference[:2], "candidate", "reference")
    mismatched_cap = [_record("1", max_tokens=256), _record("2", max_tokens=256), _record("3", max_tokens=256)]
    with pytest.raises(ValueError):
        me.compare_records(mismatched_cap, reference, "candidate", "reference")
    broken = [_record("1", error="HTTP 500"), _record("2"), _record("3")]
    with pytest.raises(ValueError):
        me.compare_records(broken, reference, "candidate", "reference")
    with pytest.raises(ValueError):
        me.compare_records(candidate, reference, "candidate", "reference", metric="missing")
