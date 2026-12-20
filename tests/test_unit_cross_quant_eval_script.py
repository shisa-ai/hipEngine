import json
from pathlib import Path

import numpy as np
import pytest

from hipengine.benchmark import cross_quant_eval as cqe
from scripts.quant_quality import cross_quant_eval as script

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "benchmarks/fixtures/teacher_logits/qwen35-08b-q8-ref-smoke-v1.json"
PROMPTS = ROOT / "benchmarks/prompts/cross-quant-eval-smoke-v1.jsonl"


def test_committed_teacher_fixture_is_valid_and_matches_prompt_source():
    fixture = cqe.load_teacher_fixture(FIXTURE)
    assert fixture["fixture_id"] == "qwen35-08b-q8-ref-smoke-v1"
    assert fixture["top_k"] == 16
    assert fixture["vocab_size"] == 248320
    assert len(fixture["sequences"]) == 3
    assert sum(len(sequence["target_ids"]) for sequence in fixture["sequences"]) == 24
    assert len(fixture["reference_model"]["sha256"]) == 64
    assert fixture["reference_model"]["size_bytes"] > 0
    assert fixture["eval_set"]["prompt_source_sha256"] == cqe.file_sha256(PROMPTS)
    assert fixture["eval_set"]["scoring_positions"]["from_position"] == 0
    assert len(cqe.teacher_fixture_eval_set_sha256(fixture)) == 64
    assert len(cqe.file_sha256(FIXTURE)) == 64
    for sequence in fixture["sequences"]:
        assert sequence["prompt_ids"]
        assert len(sequence["target_ids"]) == len(sequence["teacher_topk_ids"])
        assert all(0.0 < mass <= 1.0 for mass in sequence["teacher_mass"])


def test_load_prompt_rows_rejects_bad_rows_and_honors_limit(tmp_path):
    rows = script._load_prompt_rows(PROMPTS, None)
    assert [row["id"] for row in rows] == ["smoke_math_01", "smoke_code_01", "smoke_general_01"]
    assert len(script._load_prompt_rows(PROMPTS, 2)) == 2

    duplicate = tmp_path / "dup.jsonl"
    duplicate.write_text(
        '{"id":"a","text":"x"}\n{"id":"a","text":"y"}\n', encoding="utf-8"
    )
    with pytest.raises(script.GateError, match="duplicate"):
        script._load_prompt_rows(duplicate, None)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(script.GateError, match="no prompt rows"):
        script._load_prompt_rows(empty, None)
    missing_id = tmp_path / "bad.jsonl"
    missing_id.write_text('{"text":"x"}\n', encoding="utf-8")
    with pytest.raises(script.GateError, match="nonempty id"):
        script._load_prompt_rows(missing_id, None)


def test_quant_label_prefers_gguf_file_type_and_row_helper_validates():
    assert script._quant_label({"quant": "gguf_q4_k_m"}, {"file_type_name": "MOSTLY_Q8_0"}) == "gguf_q8_0"
    assert script._quant_label({"quant": "gguf_q4_k_m"}, {"file_type_name": "MOSTLY_Q4_K_M"}) == "gguf_q4_k_m"
    assert script._quant_label({"quant": "gguf_q4_k_m"}, {}) == "gguf_q4_k_m"
    row = script._row(np.zeros((1, 8), dtype=np.float32))
    assert row.shape == (8,)
    with pytest.raises(script.GateError):
        script._row(np.zeros((2, 8), dtype=np.float32))
    with pytest.raises(script.GateError):
        script._row(np.asarray([0.0, np.nan], dtype=np.float32))


def test_resolved_from_position_and_parser_defaults():
    fixture = cqe.load_teacher_fixture(FIXTURE)
    assert script._resolved_from_position(fixture, None) == 0
    assert script._resolved_from_position(fixture, 4) == 4
    parser = script.build_parser()
    args = parser.parse_args(
        [
            "score",
            "--fixture",
            str(FIXTURE),
            "--model",
            "a.gguf",
            "--model",
            "b.gguf",
            "--output",
            "/tmp/out.json",
            "--from-position",
            "2",
        ]
    )
    assert args.command == "score"
    assert args.model == ["a.gguf", "b.gguf"]
    assert args.from_position == 2
    capture = parser.parse_args(
        [
            "capture",
            "--model",
            "ref.gguf",
            "--prompts",
            str(PROMPTS),
            "--output",
            "/tmp/fixture.json",
        ]
    )
    assert capture.steps == 8
    assert capture.top_k == cqe.DEFAULT_TOP_K


def test_main_rejects_nonpositive_steps_and_missing_model_without_loading(tmp_path):
    assert (
        script.main(
            [
                "capture",
                "--model",
                "missing.gguf",
                "--prompts",
                str(PROMPTS),
                "--output",
                str(tmp_path / "fixture.json"),
                "--steps",
                "0",
            ]
        )
        == 2
    )
    assert (
        script.main(
            [
                "score",
                "--fixture",
                str(FIXTURE),
                "--model",
                str(tmp_path / "missing.gguf"),
                "--output",
                str(tmp_path / "report.json"),
            ]
        )
        == 2
    )
