from __future__ import annotations

import numpy as np
import pytest

from hipengine.benchmark import cross_quant_eval as cqe
from hipengine.benchmark import teacher_mass_buckets as tmb


def test_summarize_teacher_mass_buckets_positions_sequences_and_prompt_mask():
    rows = [
        {"sequence_id": "conf", "teacher_mass": 0.999, "kl_topk_nats": 0.01,
         "candidate_nll_nats": 1.0, "top1_equal": True, "is_prompt_token": False},
        {"sequence_id": "conf", "teacher_mass": 0.998, "kl_topk_nats": 0.02,
         "candidate_nll_nats": 2.0, "top1_equal": False, "is_prompt_token": False},
        {"sequence_id": "chat", "teacher_mass": 0.6, "kl_topk_nats": 0.5,
         "candidate_nll_nats": 3.0, "top1_equal": False, "is_prompt_token": True},
        {"sequence_id": "chat", "teacher_mass": 0.7, "kl_topk_nats": 0.6,
         "candidate_nll_nats": 4.0, "top1_equal": True, "is_prompt_token": False},
    ]
    result = tmb.summarize_teacher_mass_buckets(rows, high_mass_threshold=0.995)
    assert result["kind"] == tmb.KIND
    assert result["all_positions"]["rows"] == 4
    assert result["all_positions"]["mean_kl_topk_nats"] == pytest.approx(0.2825)
    assert result["high_mass_positions"]["rows"] == 2
    assert result["high_mass_positions"]["mean_kl_topk_nats"] == pytest.approx(0.015)
    assert result["high_mass_positions"]["top1_agreement_pct"] == pytest.approx(50.0)
    assert result["low_mass_positions"]["rows"] == 2
    assert result["high_mass_sequences"]["sequence_ids"] == ["conf"]
    assert result["high_mass_sequences"]["mean_kl_topk_nats"] == pytest.approx(0.015)
    assert result["by_sequence"]["conf"]["high_mass_sequence"] is True
    assert result["by_sequence"]["chat"]["high_mass_sequence"] is False
    assert result["prompt_mask"]["prompt_positions"]["rows"] == 1
    assert result["prompt_mask"]["non_prompt_positions"]["rows"] == 3
    assert result["prompt_mask"]["non_prompt_positions"]["mean_kl_topk_nats"] == pytest.approx((0.01 + 0.02 + 0.6) / 3)
    assert result["prompt_mask"]["unmasked_rows"] == 0

    partial = tmb.summarize_teacher_mass_buckets(
        [
            {"sequence_id": "s", "teacher_mass": 0.999, "kl_topk_nats": 0.1},
            {"sequence_id": "s", "teacher_mass": 0.5, "kl_topk_nats": 0.2, "is_prompt_token": True},
            {"sequence_id": "s", "teacher_mass": 0.999, "kl_topk_nats": 0.3, "is_prompt_token": False},
        ]
    )
    assert partial["prompt_mask"]["unmasked_rows"] == 1
    assert partial["prompt_mask"]["prompt_positions"]["rows"] == 1
    assert partial["prompt_mask"]["non_prompt_positions"]["rows"] == 1

    no_mask = tmb.summarize_teacher_mass_buckets(
        [{"sequence_id": "s", "teacher_mass": 0.999, "kl_topk_nats": 0.1}]
    )
    assert no_mask["prompt_mask"] is None
    with pytest.raises(ValueError):
        tmb.summarize_teacher_mass_buckets([])
    with pytest.raises(ValueError):
        tmb.summarize_teacher_mass_buckets(rows, high_mass_threshold=0.0)
    with pytest.raises(ValueError):
        tmb.summarize_teacher_mass_buckets([{"sequence_id": "s", "teacher_mass": 0.0, "kl_topk_nats": 0.1}])
    with pytest.raises(ValueError):
        tmb.summarize_teacher_mass_buckets([{"sequence_id": "s", "teacher_mass": 0.9, "kl_topk_nats": -1.0}])
    with pytest.raises(ValueError):
        tmb.summarize_teacher_mass_buckets([{"sequence_id": "", "teacher_mass": 0.9, "kl_topk_nats": 0.1}])
    with pytest.raises(ValueError):
        tmb.summarize_teacher_mass_buckets(
            [{"sequence_id": "s", "teacher_mass": 0.9, "kl_topk_nats": 0.1, "is_prompt_token": 1}]
        )


def _bucket_fixture():
    confident = np.asarray(
        [[12.0, 11.0, 10.0, 9.0, -20.0, -20.0, -20.0, -20.0]] * 4,
        dtype=np.float32,
    )
    masked = np.zeros((4, 8), dtype=np.float32)
    fixture = cqe.build_teacher_fixture(
        [
            {"id": "confident", "category": "prose", "prompt_ids": [1],
             "logits": confident, "prompt_mask": [False] * 4},
            {"id": "masked_chat", "category": "chat", "prompt_ids": [2],
             "logits": masked, "prompt_mask": [True, True, False, False]},
        ],
        fixture_id="bucket-fixture",
        description="synthetic teacher-mass bucket fixture",
        eval_set={
            "name": "bucket-eval",
            "scoring_positions": {"from_position": 0, "rule": cqe.SCORED_POSITION_RULE},
        },
        reference_model={"path": "synthetic", "sha256": "abc"},
        reference_runtime={"backend": "cpu_reference"},
        vocab_size=8,
        top_k=4,
        created_at="2026-12-21T00:00:00+00:00",
    )
    candidate_a_conf = confident.copy()
    candidate_a_conf[:, 0] += 0.15
    candidate_a_mask = masked.copy()
    candidate_a_mask[:, 0] += 5.0
    candidate_b_conf = confident.copy()
    candidate_b_conf[:, 0] += 0.8
    candidate_b_mask = masked.copy()
    candidate_a = {"confident": candidate_a_conf, "masked_chat": candidate_a_mask}
    candidate_b = {"confident": candidate_b_conf, "masked_chat": candidate_b_mask}
    return fixture, candidate_a, candidate_b


def test_cross_quant_eval_reports_teacher_mass_buckets_and_ranking_reversal():
    fixture, candidate_a, candidate_b = _bucket_fixture()
    result_a = cqe.score_teacher_fixture_logits(
        fixture, candidate_a, include_position_rows=True
    )
    result_b = cqe.score_teacher_fixture_logits(fixture, candidate_b)
    assert result_a["rows"] == 8
    buckets_a = result_a["teacher_mass_buckets"]
    buckets_b = result_b["teacher_mass_buckets"]
    assert buckets_a["high_mass_sequences"]["sequence_ids"] == ["confident"]
    assert buckets_a["high_mass_positions"]["rows"] == 4
    assert buckets_a["prompt_mask"]["prompt_positions"]["rows"] == 2
    assert buckets_a["prompt_mask"]["non_prompt_positions"]["rows"] == 6
    assert all("is_prompt_token" in row for row in result_a["per_position"])
    # All-position mean ranks candidate B better, while the high-mass bucket ranks A better.
    assert result_a["mean_kl_topk_nats"] > result_b["mean_kl_topk_nats"]
    assert buckets_a["high_mass_sequences"]["mean_kl_topk_nats"] < buckets_b["high_mass_sequences"]["mean_kl_topk_nats"]
    assert buckets_a["high_mass_positions"]["mean_kl_topk_nats"] < buckets_b["high_mass_positions"]["mean_kl_topk_nats"]
    assert buckets_a["prompt_mask"]["prompt_positions"]["mean_kl_topk_nats"] > buckets_b["prompt_mask"]["prompt_positions"]["mean_kl_topk_nats"]
    # Lowering the threshold puts the low-mass sequence in the high-mass bucket too.
    lower = cqe.score_teacher_fixture_logits(
        fixture, candidate_a, high_teacher_mass_threshold=0.4
    )
    assert lower["teacher_mass_buckets"]["high_mass_sequences"]["sequence_ids"] == [
        "confident", "masked_chat"
    ]


def test_prompt_mask_validation_and_fixture_identity():
    fixture, _, _ = _bucket_fixture()
    bad = dict(fixture)
    bad["sequences"] = [dict(sequence) for sequence in fixture["sequences"]]
    bad["sequences"][0]["prompt_mask"] = [False]
    with pytest.raises(ValueError, match="prompt_mask"):
        cqe.validate_teacher_fixture(bad)
    bad["sequences"][0]["prompt_mask"] = [False, False, False, 1]
    with pytest.raises(ValueError, match="prompt_mask"):
        cqe.validate_teacher_fixture(bad)
    base_hash = cqe.teacher_fixture_eval_set_sha256(fixture)
    changed = dict(fixture)
    changed["sequences"] = [dict(sequence) for sequence in fixture["sequences"]]
    changed["sequences"][1]["prompt_mask"] = [True, True, True, False]
    assert cqe.teacher_fixture_eval_set_sha256(changed) != base_hash
    with pytest.raises(ValueError):
        cqe.score_teacher_fixture_logits(
            fixture, {}, high_teacher_mass_threshold=0.0
        )
