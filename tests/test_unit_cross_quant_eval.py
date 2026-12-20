import json
import math
from pathlib import Path

import numpy as np
import pytest

from hipengine.benchmark import cross_quant_eval as cqe


def _fixture(*, target_ids=None, eval_from_position=0):
    # Two sequences with 3 scored rows each; vocab 8, top-k 3.
    logits_a = np.asarray(
        [
            [8.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0],
            [0.0, 7.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
            [1.0, 0.0, 6.0, 5.0, 4.0, 0.0, -1.0, -2.0],
        ],
        dtype=np.float32,
    )
    logits_b = np.asarray(
        [
            [0.0, 0.0, 9.0, 1.0, 0.0, -1.0, -2.0, -3.0],
            [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
            [2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0],
        ],
        dtype=np.float32,
    )
    sequences = [
        {
            "id": "seq_a",
            "category": "code",
            "prompt_ids": [1, 2],
            "logits": logits_a,
            **({"target_ids": target_ids["seq_a"]} if target_ids else {}),
        },
        {
            "id": "seq_b",
            "category": "general",
            "prompt_ids": [3],
            "logits": logits_b,
            **({"target_ids": target_ids["seq_b"]} if target_ids else {}),
        },
    ]
    fixture = cqe.build_teacher_fixture(
        sequences,
        fixture_id="unit-fixture",
        description="synthetic unit fixture",
        eval_set={
            "name": "unit-eval",
            "prompt_source": "synthetic",
            "prompt_source_sha256": "abc",
            "scoring_positions": {"from_position": eval_from_position, "rule": cqe.SCORED_POSITION_RULE},
        },
        reference_model={"path": "synthetic", "sha256": "def"},
        reference_runtime={"backend": "cpu_reference"},
        vocab_size=8,
        top_k=3,
        created_at="2026-12-21T00:00:00+00:00",
    )
    return fixture, logits_a, logits_b


def test_build_and_validate_fixture_records_topk_and_mass():
    fixture, logits_a, _ = _fixture()
    cqe.validate_teacher_fixture(fixture)
    assert fixture["top_k"] == 3
    assert fixture["kl_estimator"] == cqe.KL_ESTIMATOR
    seq = fixture["sequences"][0]
    assert seq["target_ids"] == [0, 1, 2]
    assert seq["teacher_topk_ids"][0] == [0, 1, 2]
    assert seq["teacher_topk_ids"][1] == [1, 2, 3]
    row0_lp = cqe._log_softmax(logits_a[0])
    expected_mass = float(np.exp(row0_lp[:3]).sum())
    assert seq["teacher_mass"][0] == pytest.approx(expected_mass, abs=1e-12)
    assert seq["teacher_topk_logprobs"][0] == pytest.approx(row0_lp[:3].tolist(), abs=1e-12)


def test_self_score_is_zero_and_perturbation_reports_kl_top1_ppl():
    fixture, logits_a, logits_b = _fixture()
    self_result = cqe.score_teacher_fixture_logits(
        fixture, {"seq_a": logits_a, "seq_b": logits_b}
    )
    assert self_result["rows"] == 6
    assert self_result["mean_kl_topk_nats"] == pytest.approx(0.0, abs=1e-12)
    assert self_result["top1_agreement_pct"] == 100.0
    assert self_result["ppl_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert self_result["teacher_mass"]["mean"] > 0.0
    assert self_result["kl_bucketed_lower_bound_nats"] == pytest.approx(0.0, abs=1e-12)

    changed = logits_a.copy()
    changed[0, 4] = 20.0  # flip top-1 away from teacher token 0
    changed[1, 0] = 30.0  # lower probability on teacher token 1
    result = cqe.score_teacher_fixture_logits(
        fixture, {"seq_a": changed, "seq_b": logits_b}
    )
    assert result["mean_kl_topk_nats"] > 0.0
    assert result["top1_mismatch_count"] >= 2
    assert result["top1_agreement_pct"] < 100.0
    assert result["mean_nll_nats"] > self_result["mean_nll_nats"]
    assert result["by_sequence"]["seq_a"]["mean_kl_topk_nats"] > 0.0
    assert result["by_sequence"]["seq_b"]["mean_kl_topk_nats"] == pytest.approx(0.0, abs=1e-12)


def test_truncated_kl_matches_manual_formula_and_teacher_mass():
    fixture, logits_a, logits_b = _fixture()
    candidate = logits_a.copy()
    candidate[0] = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    result = cqe.score_teacher_fixture_logits(
        fixture, {"seq_a": candidate, "seq_b": logits_b}
    )
    teacher_lp = np.asarray(fixture["sequences"][0]["teacher_topk_logprobs"][0])
    teacher_ids = fixture["sequences"][0]["teacher_topk_ids"][0]
    candidate_lp = cqe._log_softmax(candidate[0])
    expected = float(np.sum(np.exp(teacher_lp) * (teacher_lp - candidate_lp[teacher_ids])))
    expected_rows = [
        expected,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    assert result["mean_kl_topk_nats"] == pytest.approx(np.mean(expected_rows), abs=1e-12)
    assert result["teacher_mass"]["mean"] == pytest.approx(
        float(np.mean([row for seq in fixture["sequences"] for row in seq["teacher_mass"]])),
        abs=1e-12,
    )


def test_from_position_filters_rows_and_out_of_range_fails():
    fixture, logits_a, logits_b = _fixture(eval_from_position=1)
    result = cqe.score_teacher_fixture_logits(
        fixture, {"seq_a": logits_a, "seq_b": logits_b}
    )
    assert result["from_position"] == 1
    assert result["rows"] == 4
    assert result["by_sequence"]["seq_a"]["rows"] == 2
    override = cqe.score_teacher_fixture_logits(
        fixture, {"seq_a": logits_a, "seq_b": logits_b}, from_position=2
    )
    assert override["rows"] == 2
    with pytest.raises(ValueError, match="leaves no scored rows"):
        cqe.score_teacher_fixture_logits(
            fixture, {"seq_a": logits_a, "seq_b": logits_b}, from_position=3
        )
    with pytest.raises(ValueError, match="nonnegative"):
        cqe.score_teacher_fixture_logits(
            fixture, {"seq_a": logits_a, "seq_b": logits_b}, from_position=-1
        )


def test_non_top1_target_reports_teacher_nll_only_when_supported():
    fixture, logits_a, logits_b = _fixture(
        target_ids={"seq_a": [0, 1, 7], "seq_b": [2, 5, 0]}
    )
    result = cqe.score_teacher_fixture_logits(
        fixture, {"seq_a": logits_a, "seq_b": logits_b}
    )
    # seq_a row 2 target 7 and seq_b row 1 target 5 are outside teacher top-3.
    assert result["by_sequence"]["seq_a"]["reference_mean_nll_nats"] is None
    assert result["reference_mean_nll_nats"] is None
    assert result["ppl_ratio"] is None
    assert result["ppl"] == pytest.approx(
        math.exp(result["mean_nll_nats"]), rel=1e-12
    )


def test_fixture_validation_rejects_malformed_inputs_and_scores_bad_logits():
    fixture, logits_a, logits_b = _fixture()
    bad = json.loads(json.dumps(fixture))
    bad["kind"] = "wrong"
    with pytest.raises(ValueError, match="kind"):
        cqe.validate_teacher_fixture(bad)

    bad = json.loads(json.dumps(fixture))
    bad["sequences"][0]["teacher_topk_ids"][0][0] = 99
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        cqe.validate_teacher_fixture(bad)

    bad = json.loads(json.dumps(fixture))
    bad["sequences"][0]["teacher_topk_logprobs"][0] = [-2.0, -1.0, -3.0]
    with pytest.raises(ValueError, match="non-increasing"):
        cqe.validate_teacher_fixture(bad)

    bad = json.loads(json.dumps(fixture))
    bad["sequences"][0]["teacher_mass"][0] = 0.123
    with pytest.raises(ValueError, match="teacher_mass"):
        cqe.validate_teacher_fixture(bad)

    bad = json.loads(json.dumps(fixture))
    bad["sequences"][0]["id"] = bad["sequences"][1]["id"]
    with pytest.raises(ValueError, match="duplicate sequence id"):
        cqe.validate_teacher_fixture(bad)

    with pytest.raises(ValueError, match="missing fixture sequences"):
        cqe.score_teacher_fixture_logits(fixture, {"seq_a": logits_a})
    with pytest.raises(ValueError, match="unexpected sequences"):
        cqe.score_teacher_fixture_logits(
            fixture, {"seq_a": logits_a, "seq_b": logits_b, "extra": logits_a}
        )
    wrong_shape = logits_a[:2]
    with pytest.raises(ValueError, match="must have shape"):
        cqe.score_teacher_fixture_logits(
            fixture, {"seq_a": wrong_shape, "seq_b": logits_b}
        )
    nonfinite = logits_a.copy()
    nonfinite[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        cqe.score_teacher_fixture_logits(
            fixture, {"seq_a": nonfinite, "seq_b": logits_b}
        )


def test_eval_set_identity_ignores_teacher_values_but_tracks_prompts_targets(tmp_path):
    fixture, _, _ = _fixture()
    identity = cqe.teacher_fixture_eval_set_sha256(fixture)
    changed_teacher = json.loads(json.dumps(fixture))
    changed_teacher["sequences"][0]["teacher_topk_logprobs"][0] = [
        -0.5,
        -2.1,
        -3.1,
    ]
    changed_teacher["sequences"][0]["teacher_mass"][0] = float(
        sum(math.exp(value) for value in changed_teacher["sequences"][0]["teacher_topk_logprobs"][0])
    )
    assert cqe.teacher_fixture_eval_set_sha256(changed_teacher) == identity
    changed_prompt = json.loads(json.dumps(fixture))
    changed_prompt["sequences"][0]["prompt_ids"][0] = 7
    assert cqe.teacher_fixture_eval_set_sha256(changed_prompt) != identity
    changed_target = json.loads(json.dumps(fixture))
    changed_target["sequences"][0]["target_ids"][0] = 7
    assert cqe.teacher_fixture_eval_set_sha256(changed_target) != identity

    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    loaded = cqe.load_teacher_fixture(path)
    assert loaded == fixture
    assert cqe.file_sha256(path) == cqe.file_sha256(path)
    with pytest.raises(FileNotFoundError):
        cqe.load_teacher_fixture(tmp_path / "missing.json")


def test_model_file_identity_hashes_file_and_directory(tmp_path):
    file_path = tmp_path / "quant.gguf"
    file_path.write_bytes(b"quant-bytes")
    identity = cqe.model_file_identity(file_path)
    assert identity["path_type"] == "file"
    assert identity["size_bytes"] == len(b"quant-bytes")
    assert identity["sha256"] == cqe.file_sha256(file_path)

    directory = tmp_path / "shard_dir"
    directory.mkdir()
    (directory / "a.bin").write_bytes(b"a")
    (directory / "b.bin").write_bytes(b"bb")
    dir_identity = cqe.model_file_identity(directory)
    assert dir_identity["path_type"] == "directory"
    assert dir_identity["file_count"] == 2
    assert dir_identity["size_bytes"] == 3
    assert len(dir_identity["sha256"]) == 64
    with pytest.raises(FileNotFoundError):
        cqe.model_file_identity(tmp_path / "missing")


def test_topk_teacher_row_is_deterministic_for_ties_and_repo_identity_has_head():
    tied = np.zeros(8, dtype=np.float32)
    row = cqe.topk_teacher_row(tied, 3)
    assert row["ids"] == [0, 1, 2]
    assert row["mass"] == pytest.approx(3.0 / 8.0, abs=1e-12)
    build = cqe.repo_build_identity(Path(__file__).resolve().parents[1])
    assert len(build["head"]) == 40
    assert isinstance(build["tracked_clean"], bool)
    assert isinstance(build["untracked_count"], int)


def test_position_buckets_and_truncation_are_reported_with_optional_rows():
    fixture, logits_a, logits_b = _fixture()
    result = cqe.score_teacher_fixture_logits(
        fixture, {"seq_a": logits_a, "seq_b": logits_b}
    )
    assert result["teacher_topk_truncated"] is True
    assert "top-k" in result["kl_truncation_note"]
    assert result["position_buckets"]["0-16"]["rows"] == 6
    assert result["position_buckets"]["16-64"]["rows"] == 0
    assert result["position_buckets_by_domain"]["code"]["overall"]["rows"] == 3
    assert result["position_buckets_by_domain"]["general"]["buckets"]["0-16"]["rows"] == 3
    assert result["position_buckets_definition"][0]["label"] == "0-16"
    assert "per_position" not in result

    with_rows = cqe.score_teacher_fixture_logits(
        fixture,
        {"seq_a": logits_a, "seq_b": logits_b},
        include_position_rows=True,
    )
    rows = with_rows["per_position"]
    assert len(rows) == 6
    assert {row["category"] for row in rows} == {"code", "general"}
    assert [row["position"] for row in rows if row["sequence_id"] == "seq_a"] == [0, 1, 2]
    assert all("kl_topk_nats" in row and "candidate_nll_nats" in row for row in rows)


def test_window_vs_cut_compares_same_last_tokens():
    vocab = 8
    rng = np.random.default_rng(17)
    window_logits = rng.normal(0.0, 1.0, size=(8, vocab)).astype(np.float32)
    cut_logits = window_logits[4:].copy()
    fixture = cqe.build_teacher_fixture(
        [
            {
                "id": "window",
                "category": "code",
                "prompt_ids": [1, 2],
                "target_ids": [0, 1, 2, 3, 4, 5, 6, 7],
                "logits": window_logits,
            },
            {
                "id": "cut",
                "category": "code",
                "prompt_ids": [3, 4],
                "target_ids": [4, 5, 6, 7],
                "logits": cut_logits,
            },
        ],
        fixture_id="window-cut-fixture",
        description="synthetic window-vs-cut fixture",
        eval_set={
            "name": "unit-eval",
            "scoring_positions": {
                "from_position": 0,
                "rule": cqe.SCORED_POSITION_RULE,
            },
        },
        reference_model={"path": "synthetic", "sha256": "def"},
        reference_runtime={"backend": "cpu_reference"},
        vocab_size=vocab,
        top_k=3,
        created_at="2026-12-21T00:00:00+00:00",
    )
    candidate_window = window_logits.copy()
    candidate_cut = cut_logits.copy()
    candidate_window[5, 0] = 12.0
    candidate_cut[1, 0] = 12.0  # same token position (window position 5)
    combined = cqe.compare_window_and_cut_logits(
        fixture,
        {"window": candidate_window, "cut": candidate_cut},
        window_sequence_id="window",
        cut_sequence_id="cut",
    )
    assert combined["metrics"]["rows"] == 12
    assert "per_position" in combined["metrics"]
    comparison = combined["window_cut"]
    assert comparison["matched_tokens"] == 4
    assert comparison["cut_offset"] == 4
    assert comparison["window_position_range"] == [0, 7]
    assert comparison["matched_window_position_range"] == [4, 7]
    assert comparison["delta"]["overall"]["mean_kl_delta"] == pytest.approx(0.0, abs=1e-12)
    assert comparison["window"]["overall"]["mean_kl"] > 0.0
    assert comparison["cut"]["overall"]["mean_kl"] > 0.0
