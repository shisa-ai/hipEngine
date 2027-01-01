from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine.benchmark.provenance import validate_artifact_provenance

from scripts.gguf_mtp_category_bench import (
    DEFAULT_FULL_PROMPT_IDS,
    DEFAULT_HELDOUT_PROMPT_IDS,
    DEFAULT_PROMPTS,
    BenchError,
    aggregate_rows,
    build_one_command,
    build_split_contract,
    build_summary,
    compare_objective_metrics,
    compare_objective_metrics_for_budgets,
    load_prompt_rows,
    objective_metrics_for_budget,
    parse_budgets,
    populate_objective_metrics,
    prompt_sha256,
    repo_provenance,
    validate_speed_claim_contract,
    validate_attached_true_ar_timing_protocol,
    write_markdown,
)
from scripts.gguf_true_ar_category_bench import build_true_ar_artifact


@pytest.fixture(autouse=True)
def _synthetic_provenance_backend(monkeypatch):
    """Artifact-contract fixtures do not execute GPU work, including dry-run CLI."""
    monkeypatch.setenv("HIPENGINE_BACKEND", "cpu_reference")
    monkeypatch.delenv("HIPENGINE_HIP_ARCH", raising=False)


TEST_REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_MODEL = "/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
TEST_PROMPTS = "benchmarks/prompts/mtpbench-code-general-ja.jsonl"
TEST_REPO_PROVENANCE = {
    "repo_root": str(TEST_REPO_ROOT),
    "git_commit": "test-commit",
    "git_branch": "test-branch",
    "git_tracked_dirty": False,
    "git_untracked_count": 0,
}
TEST_SUMMARY_COMMANDS = ["python3 scripts/gguf_mtp_category_bench.py --budgets 1 --output summary.json"]
TEST_TRUE_AR_COMMANDS = ["python3 scripts/gguf_true_ar_category_bench.py --output true-ar.json"]
TEST_TRUE_AR_PROTOCOL = {
    "model": TEST_MODEL,
    "model_normalized": str(Path(TEST_MODEL).resolve(strict=False)),
    "quant": "UD-Q4_K_M GGUF",
    "quant_normalized": "UD-Q4_K_M GGUF",
    "prompt_file": TEST_PROMPTS,
    "prompt_file_normalized": str((TEST_REPO_ROOT / TEST_PROMPTS).resolve(strict=False)),
    "decode_tokens": 10,
    "warmup_decode_tokens": 1,
    "prompt_count": 10,
}
TEST_TRUE_AR_TIMING_PROTOCOL = {
    "decode_path": "graph_replay",
    "graph_replay_decode": True,
    "graph_steps_per_replay": 1,
    "graph_capture_in_decode_ms": True,
    "decode_repack": True,
    "effective_decode_repack": True,
    "use_gemv_decode": True,
    "effective_use_gemv_decode": True,
    "use_wmma_prefill": True,
    "effective_use_wmma_prefill": True,
}
TEST_SUMMARY_ARTIFACT = {"schema": 1, "kind": "hipengine_gguf_mtp_category_matrix"}
TEST_ATTACHED_TRUE_AR_ARTIFACT = {
    "artifact_schema": 1,
    "artifact_kind": "hipengine_gguf_true_ar_category_baseline",
}
TEST_SUMMARY_PROMPTS = [
    {
        "id": "code_merge_intervals",
        "category": "code",
        "prompt_chars": len("write code"),
        "prompt_sha256": prompt_sha256("write code"),
    }
]


def _row(prompt_id: str, category: str, *, output: int, accepted: int, drafts: int, ar_ms: float, draft_ms: float) -> dict:
    return {
        "prompt_id": prompt_id,
        "category": category,
        "suite_category": category,
        "workload": {
            "decode_repack": True,
            "use_wmma_prefill": True,
            "use_gemv_decode": True,
            "effective_use_wmma_prefill": True,
            "effective_use_gemv_decode": True,
        },
        "metrics": {
            "total_output_tokens": output,
            "total_accepted": accepted,
            "total_drafts": drafts,
            "total_cycle_ms": ar_ms + draft_ms,
        },
        "cycles": [
            {
                "visible_output_tokens": output,
                "generated_draft_tokens": drafts,
                "accepted_draft_tokens": accepted,
                "ar_decode_ms": ar_ms,
                "mtp_draft_ms": draft_ms,
                "target_verify_layer_passes": output,
                "target_verify_rows_evaluated": output,
                "target_verify_serial_rows": output,
                "target_verify_graph_rows": 0,
                "target_verify_block_passes": 0,
                "target_verify_block_rows": 0,
                "target_verify_replay_rows": 0,
                "target_verify_direct_commit_rows": 0,
                "target_verify_discarded_rows": 0,
            }
        ],
    }


def test_parse_budgets_rejects_duplicate_values() -> None:
    with pytest.raises(BenchError, match="--budgets must not contain duplicates: \\[1\\]"):
        parse_budgets("1,5,1")


def test_parse_budgets_wraps_non_integer_values() -> None:
    with pytest.raises(BenchError, match="--budgets entries must be integers"):
        parse_budgets("1,bad")


def test_aggregate_rows_propagates_optional_cycle_stage_timings() -> None:
    row = _row("code_1", "code", output=3, accepted=1, drafts=2, ar_ms=38.0, draft_ms=9.0)
    row["cycles"][0]["cycle_wall_ms"] = 50.0
    row["cycles"][0]["stage_timings_ms"] = {
        "draft_initial": 9.0,
        "target_block_forward": 38.0,
        "accept_policy_and_seed": 1.0,
    }

    metrics = aggregate_rows([row])

    assert metrics["cycle_wall_ms_count"] == 1
    assert metrics["cycle_wall_ms_total"] == 50.0
    assert metrics["cycle_wall_ms_per_output"] == pytest.approx(50.0 / 3.0)
    assert metrics["cycle_wall_over_legacy_ms_total"] == 3.0
    assert metrics["cycle_wall_over_legacy_ms_per_output"] == 1.0
    assert metrics["stage_timing_totals_ms"] == {
        "accept_policy_and_seed": 1.0,
        "draft_initial": 9.0,
        "target_block_forward": 38.0,
    }
    assert metrics["stage_timing_per_output_ms"]["target_block_forward"] == pytest.approx(38.0 / 3.0)
    assert metrics["stage_timing_per_cycle_ms"]["draft_initial"] == 9.0
    assert metrics["cycle_histograms"] == {
        "generated_draft_tokens": {"2": 1},
        "accepted_draft_tokens": {"1": 1},
        "visible_output_tokens": {"3": 1},
        "target_verify_layer_passes": {"3": 1},
        "target_verify_rows_evaluated": {"3": 1},
        "target_verify_block_rows": {"0": 1},
        "target_verify_replay_rows": {"0": 1},
        "target_verify_direct_commit_rows": {"0": 1},
        "target_verify_discarded_rows": {"0": 1},
        "target_verify_rows_minus_visible_output": {"0": 1},
    }


def test_build_one_command_forwards_max_output_tokens() -> None:
    cmd = build_one_command(
        python="python3",
        model=Path("/tmp/model.gguf"),
        prompt="hello",
        budget=2,
        cycles=10,
        max_output_tokens=24,
        output=Path("/tmp/out.json"),
        extra_args=["--llama-compat"],
    )

    assert "--max-output-tokens" in cmd
    assert cmd[cmd.index("--max-output-tokens") + 1] == "24"
    assert cmd[-1] == "--llama-compat"


def test_category_summary_allows_variable_cycles_with_max_output_tokens() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=3,
        max_output_tokens=24,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=4, accepted=2, drafts=2, ar_ms=40.0, draft_ms=10.0)
    row["cycles"] = [
        {
            **row["cycles"][0],
            "visible_output_tokens": 3,
            "generated_draft_tokens": 2,
            "accepted_draft_tokens": 2,
            "ar_decode_ms": 30.0,
            "mtp_draft_ms": 8.0,
            "target_verify_layer_passes": 1,
            "target_verify_rows_evaluated": 3,
            "target_verify_serial_rows": 0,
            "target_verify_block_passes": 1,
            "target_verify_block_rows": 3,
        },
        {
            **row["cycles"][0],
            "visible_output_tokens": 1,
            "generated_draft_tokens": 0,
            "accepted_draft_tokens": 0,
            "ar_decode_ms": 10.0,
            "mtp_draft_ms": 2.0,
            "target_verify_layer_passes": 1,
            "target_verify_rows_evaluated": 1,
            "target_verify_serial_rows": 1,
            "target_verify_block_passes": 0,
            "target_verify_block_rows": 0,
        },
    ]

    summary = build_summary(args=args, prompts=prompts, raw={1: [row]}, commands=[])

    assert summary["cycles"] == 3
    assert summary["max_output_tokens"] == 24
    assert summary["totals"]["b1"]["cycle_histograms"]["visible_output_tokens"] == {"3": 1, "1": 1}
    assert "max_output_tokens is active" in summary["diagnostic_notes"][-1]


@pytest.mark.parametrize("text", ["", " ", "1,", ",1", "1,,5"])
def test_parse_budgets_rejects_empty_entries(text: str) -> None:
    with pytest.raises(BenchError, match="--budgets entries must be non-empty integers"):
        parse_budgets(text)


def test_category_summary_marks_b1_verifier_off_as_non_promotable() -> None:
    """A verifier-derived ``off`` row is not a true AR/no-MTP baseline.

    This prevents the native diagnostic category wrapper from being reused as a
    retained "MTP beats AR" speed table until the harness measures a separate
    autoregressive generation path over the same prompt suite.
    """
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "general_1", "category": "general_en", "prompt": "explain"},
    ]
    raw = {
        1: [
            _row("code_1", "code", output=1, accepted=0, drafts=1, ar_ms=10.0, draft_ms=2.0),
            _row("general_1", "general_en", output=2, accepted=1, drafts=1, ar_ms=20.0, draft_ms=3.0),
        ],
        5: [
            _row("code_1", "code", output=1, accepted=0, drafts=5, ar_ms=10.0, draft_ms=10.0),
            _row("general_1", "general_en", output=2, accepted=1, drafts=5, ar_ms=20.0, draft_ms=12.0),
        ],
    }

    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=[])

    assert summary["status"] == "diagnostic_retained"
    assert summary["repo"]["repo_root"]
    assert set(summary["repo"]) == {"repo_root", "git_commit", "git_branch", "git_tracked_dirty", "git_untracked_count"}
    provenance = validate_artifact_provenance(summary["provenance"])
    assert provenance["resolved_backend"] != "auto"
    assert provenance["model_path"] == str(Path(args.model).resolve())
    assert isinstance(provenance["model_fingerprint"]["exists"], bool)
    assert provenance["quant"] == "gguf_q4_k_m"
    assert summary["performance_claim"] is False
    assert summary["speed_claim_eligible"] is False
    assert summary["true_ar_comparison_available"] is False
    assert "true AR baseline" in summary["promotion_blocker"]
    assert summary["ar_baseline_contract"] == {
        "required_for_speed_claims": "true_no_mtp_autoregressive_generation",
        "current_off_kind": "verifier_derived_from_b1_target_ar",
        "current_off_true_autoregressive_path": False,
    }
    assert summary["true_ar_baseline"] == {
        "available": False,
        "true_autoregressive_path": False,
        "same_prompt_suite": False,
        "same_timing_protocol": False,
        "source": None,
    }
    assert summary["prompts"][0]["prompt_sha256"] == prompt_sha256("write code")
    assert summary["totals"]["off"]["baseline_kind"] == "verifier_derived_from_b1_target_ar"
    assert summary["totals"]["off"]["true_autoregressive_path"] is False
    assert summary["totals"]["b1"]["target_verify_layer_passes"] == 3
    assert summary["totals"]["b1"]["target_verify_rows_evaluated"] == 3
    assert summary["totals"]["b1"]["target_verify_serial_rows"] == 3
    assert summary["totals"]["b1"]["target_verify_layer_passes_per_output"] == 1.0
    assert summary["totals"]["b1"]["target_verify_rows_per_output"] == 1.0
    assert summary["totals"]["b1"]["target_verify_replay_rows_per_output"] == 0.0
    assert summary["categories"]["code"]["off"]["true_autoregressive_path"] is False


def test_category_summary_rejects_raw_rows_without_production_mtp_timing_metadata() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    del row["workload"]

    with pytest.raises(BenchError, match="raw row code_1 requires workload timing/protocol metadata"):
        build_summary(args=args, prompts=prompts, raw={1: [row]}, commands=[])


def test_category_summary_rejects_raw_rows_without_effective_gemv_mtp_decode() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["workload"]["effective_use_gemv_decode"] = False

    with pytest.raises(BenchError, match="raw row code_1 requires workload.effective_use_gemv_decode=True"):
        build_summary(args=args, prompts=prompts, raw={1: [row]}, commands=[])


def test_category_summary_rejects_impossible_acceptance_metrics() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=2, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="accepted draft tokens exceed proposed drafts"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_accepted_tokens_exceeding_output_tokens() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=11, drafts=11, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="accepted draft tokens exceed output tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_allows_ar_fallback_zero_draft_denominator() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=0, drafts=0, ar_ms=100.0, draft_ms=0.0)]}

    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=[])

    assert summary["totals"]["b1"]["total_drafts"] == 0
    assert summary["totals"]["b1"]["total_accepted"] == 0
    assert summary["totals"]["b1"]["draft_acceptance"] == 0.0
    assert summary["totals"]["b1"]["accepted_per_output"] == 0.0


def test_category_summary_rejects_non_positive_total_cycle_ms() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["metrics"]["total_cycle_ms"] = 0.0
    raw = {1: [row]}

    with pytest.raises(BenchError, match="non-positive total_cycle_ms"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_total_cycle_ms_not_matching_cycle_sum() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["metrics"]["total_cycle_ms"] = 50.0
    raw = {1: [row]}

    with pytest.raises(BenchError, match="metrics.total_cycle_ms for code_1 must match sum of cycle timings"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_total_output_tokens_not_matching_cycle_sum() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["cycles"][0]["visible_output_tokens"] = 9
    raw = {1: [row]}

    with pytest.raises(BenchError, match="metrics.total_output_tokens for code_1 must match sum of cycle visible_output_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_total_drafts_not_matching_cycle_sum() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=2, ar_ms=100.0, draft_ms=10.0)
    row["cycles"][0]["generated_draft_tokens"] = 1
    raw = {1: [row]}

    with pytest.raises(BenchError, match="metrics.total_drafts for code_1 must match sum of cycle generated_draft_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_total_accepted_not_matching_cycle_sum() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=2, ar_ms=100.0, draft_ms=10.0)
    row["cycles"][0]["accepted_draft_tokens"] = 0
    raw = {1: [row]}

    with pytest.raises(BenchError, match="metrics.total_accepted for code_1 must match sum of cycle accepted_draft_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_cycle_accepted_drafts_exceeding_generated_drafts() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=2, drafts=2, ar_ms=100.0, draft_ms=10.0)
    row["cycles"][0]["generated_draft_tokens"] = 1
    raw = {1: [row]}

    with pytest.raises(BenchError, match="cycle 0 for code_1 accepted_draft_tokens exceeds generated_draft_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_raw_cycle_count_mismatch() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=2,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="raw row code_1 cycles length must match build summary args.cycles=2"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("ar_decode_ms", -1.0, "negative timing"),
        ("mtp_draft_ms", -1.0, "negative timing"),
        ("mtp_draft_ms", float("nan"), "non-finite timing"),
        ("ar_decode_ms", True, "non-numeric timing"),
        ("ar_decode_ms", False, "non-numeric timing"),
        ("mtp_draft_ms", "10.0", "non-numeric timing"),
        ("mtp_draft_ms", "", "non-numeric timing"),
    ],
)
def test_category_summary_rejects_invalid_cycle_timings(field: str, value: object, message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["cycles"][0][field] = value
    raw = {1: [row]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("visible_output_tokens", "cycle 0 for code_1 missing visible_output_tokens"),
        ("generated_draft_tokens", "cycle 0 for code_1 missing generated_draft_tokens"),
        ("accepted_draft_tokens", "cycle 0 for code_1 missing accepted_draft_tokens"),
        ("ar_decode_ms", "cycle 0 for code_1 missing ar_decode_ms"),
        ("mtp_draft_ms", "cycle 0 for code_1 missing mtp_draft_ms"),
    ],
)
def test_category_summary_rejects_missing_cycle_timing_fields(field: str, message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    del row["cycles"][0][field]
    raw = {1: [row]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("total_output_tokens", "10", "non-positive output token count"),
        ("total_accepted", True, "negative metric in row"),
        ("total_drafts", 1.5, "invalid draft token count in row"),
    ],
)
def test_category_summary_rejects_non_integer_raw_metric_counts(field: str, value: object, message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["metrics"][field] = value
    raw = {1: [row]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("prompt_update", "message"),
    [
        ({"id": 123}, r"prompt suite prompts\[0\]\.id must be a non-empty string"),
        ({"id": "   "}, r"prompt suite prompts\[0\]\.id must be a non-empty string"),
        ({"category": 123}, "prompt suite prompt code_1.category must be a non-empty string"),
        ({"category": "   "}, "prompt suite prompt code_1.category must be a non-empty string"),
        ({"prompt": 123}, "prompt suite prompt code_1.prompt must be a non-empty string"),
        ({"prompt": "   "}, "prompt suite prompt code_1.prompt must be a non-empty string"),
    ],
)
def test_category_summary_rejects_non_string_input_prompt_rows(prompt_update: dict[str, object], message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompt = {"id": "code_1", "category": "code", "prompt": "write code"}
    prompt.update(prompt_update)
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=[prompt], raw=raw, commands=[])


def test_category_summary_rejects_duplicate_input_prompt_ids() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "code_1", "category": "code", "prompt": "write more code"},
    ]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="prompt suite contains duplicate prompt id: code_1"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("row_update", "message"),
    [
        ({"prompt_id": 123}, r"budget b1 rows\[0\] prompt_id must be a non-empty string"),
        ({"prompt_id": "   "}, r"budget b1 rows\[0\] prompt_id must be a non-empty string"),
        ({"suite_category": 123}, r"budget b1 rows\[0\] suite_category for code_1 must be a non-empty string"),
        ({"suite_category": "   "}, r"budget b1 rows\[0\] suite_category for code_1 must be a non-empty string"),
        ({"category": 123}, r"budget b1 rows\[0\] category for code_1 must be a non-empty string"),
        ({"category": "   "}, r"budget b1 rows\[0\] category for code_1 must be a non-empty string"),
    ],
)
def test_category_summary_rejects_non_string_raw_row_identity(row_update: dict[str, object], message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row.update(row_update)
    raw = {1: [row]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_conflicting_raw_prompt_identity_fields() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["suite_id"] = "code_1"
    row["prompt_id"] = "other_prompt"
    raw = {1: [row]}

    with pytest.raises(BenchError, match="budget b1 rows\\[0\\] raw prompt identity fields must agree"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_conflicting_raw_category_identity_fields() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    row = _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
    row["suite_category"] = "code"
    row["category"] = "general_en"
    raw = {1: [row]}

    with pytest.raises(BenchError, match="budget b1 rows\\[0\\] raw category identity fields must agree for code_1"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("arg_update", "message"),
    [
        ({"model": True}, "build summary args.model must be a non-empty string or Path"),
        ({"prompts": 123}, "build summary args.prompts must be a non-empty string or Path"),
        ({"raw_root": False}, "build summary args.raw_root must be a non-empty string or Path"),
        ({"cycles": "1"}, "build summary args.cycles must be a positive integer"),
        ({"cycles": 0}, "build summary args.cycles must be a positive integer"),
    ],
)
def test_category_summary_rejects_coerced_build_summary_args(arg_update: dict[str, object], message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    for key, value in arg_update.items():
        setattr(args, key, value)
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("commands", "message"),
    [
        ("python3 bench.py", "build summary requires commands list"),
        ([123], r"build summary commands\[0\] must be a non-empty string"),
        (["   "], r"build summary commands\[0\] must be a non-empty string"),
    ],
)
def test_category_summary_rejects_malformed_build_summary_commands(commands: object, message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=commands)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({0: []}, "raw MTP budget keys must be positive integers, got 0"),
        ({True: []}, "raw MTP budget keys must be positive integers, got True"),
        ({"1": []}, "raw MTP budget keys must be positive integers, got '1'"),
        ({1: "not rows"}, "budget b1 rows must be a list"),
    ],
)
def test_category_summary_rejects_malformed_raw_budget_map(raw: object, message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("raw_rows", "message"),
    [
        (
            [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)],
            "missing prompt rows",
        ),
        (
            [
                _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
                _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
                _row("general_1", "general_en", output=20, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
            ],
            "duplicate prompt rows",
        ),
        (
            [
                _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
                _row("general_1", "code", output=20, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
            ],
            "category mismatch",
        ),
    ],
)
def test_category_summary_rejects_bad_budget_prompt_coverage(raw_rows: list[dict], message: str) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "general_1", "category": "general_en", "prompt": "explain"},
    ]

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw={1: raw_rows}, commands=[])


def test_category_summary_reports_train_heldout_and_full_suite_metrics() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [
        {"id": "code_merge_intervals", "category": "code", "prompt": "p"},
        {"id": "code_topological_sort", "category": "code", "prompt": "p"},
        {"id": "code_lru_cache", "category": "code", "prompt": "p"},
        {"id": "code_markdown_table", "category": "code", "prompt": "p"},
        {"id": "general_en_plan", "category": "general_en", "prompt": "p"},
        {"id": "general_en_explain", "category": "general_en", "prompt": "p"},
        {"id": "general_ja_plan", "category": "general_ja", "prompt": "p"},
        {"id": "general_ja_explain", "category": "general_ja", "prompt": "p"},
        {"id": "mixed_ja_en_translate", "category": "mixed_ja_en", "prompt": "p"},
        {"id": "mixed_ja_en_review", "category": "mixed_ja_en", "prompt": "p"},
    ]

    def rows_for_budget(budget: int) -> list[dict]:
        rows = []
        for prompt in prompts:
            is_heldout = prompt["id"] in DEFAULT_HELDOUT_PROMPT_IDS
            accepted = min(2 if is_heldout else 1, budget)
            rows.append(
                _row(
                    prompt["id"],
                    prompt["category"],
                    output=10,
                    accepted=accepted,
                    drafts=budget,
                    ar_ms=10.0,
                    draft_ms=float(budget),
                )
            )
        return rows

    summary = build_summary(args=args, prompts=prompts, raw={1: rows_for_budget(1), 5: rows_for_budget(5)}, commands=[])
    split_contract = summary["splits"]["contract"]

    assert split_contract["heldout_ids"] == [
        "code_markdown_table",
        "general_en_explain",
        "general_ja_explain",
        "mixed_ja_en_review",
    ]
    assert split_contract["train_ids"] == [
        "code_merge_intervals",
        "code_topological_sort",
        "code_lru_cache",
        "general_en_plan",
        "general_ja_plan",
        "mixed_ja_en_translate",
    ]
    assert split_contract["heldout_has_all_present_categories"] is True
    assert split_contract["missing_default_heldout_ids"] == []

    assert summary["splits"]["full"]["metrics"]["b5"]["prompts"] == 10
    assert summary["splits"]["train"]["metrics"]["b5"]["prompts"] == 6
    assert summary["splits"]["heldout"]["metrics"]["b5"]["prompts"] == 4
    assert summary["splits"]["train"]["metrics"]["b5"]["accepted_per_output"] == 0.1
    assert summary["splits"]["heldout"]["metrics"]["b5"]["accepted_per_output"] == 0.2
    assert summary["splits"]["full"]["metrics"]["b5"]["accepted_per_output"] == 0.14


def test_default_prompt_fixture_keeps_one_heldout_per_category() -> None:
    prompts = load_prompt_rows(DEFAULT_PROMPTS)
    contract = build_split_contract(prompts)

    assert len(prompts) == 10
    assert contract["default_full_ids"] == list(DEFAULT_FULL_PROMPT_IDS)
    assert contract["full_ids"] == list(DEFAULT_FULL_PROMPT_IDS)
    assert contract["full_suite_matches_default"] is True
    assert set(contract["heldout_ids"]) == DEFAULT_HELDOUT_PROMPT_IDS
    assert contract["heldout_ids"] == [
        "code_markdown_table",
        "general_en_explain",
        "general_ja_explain",
        "mixed_ja_en_review",
    ]
    assert len(contract["train_ids"]) == 6
    assert contract["heldout_has_all_present_categories"] is True
    assert contract["missing_default_heldout_ids"] == []
    assert contract["missing_default_full_ids"] == []
    assert contract["extra_vs_default_full_ids"] == []
    assert contract["heldout_categories"] == ["code", "general_en", "general_ja", "mixed_ja_en"]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (["not", "an", "object"], "prompt row must be an object"),
        ({"category": "code", "prompt": "write code"}, "prompt id must be a non-empty string"),
        ({"name": "code_1", "category": "code", "prompt": "write code"}, "prompt id must be a non-empty string"),
        ({"id": 123, "category": "code", "prompt": "write code"}, "prompt id must be a non-empty string"),
        ({"id": "   ", "category": "code", "prompt": "write code"}, "prompt id must be a non-empty string"),
        ({"id": "code_1", "prompt": "write code"}, "category must be a non-empty string"),
        ({"id": "code_1", "category": 123, "prompt": "write code"}, "category must be a non-empty string"),
        ({"id": "code_1", "category": "   ", "prompt": "write code"}, "category must be a non-empty string"),
        ({"id": "code_1", "category": "code", "prompt": 123}, "prompt text must be a string"),
        ({"id": "code_1", "category": "code", "prompt": "   "}, "prompt text is empty"),
        (
            {
                "id": "code_1",
                "category": "code",
                "prompt": "write code",
                "messages": [{"role": "user", "content": "write different code"}],
            },
            r"expected exactly one of prompt or messages\[\]",
        ),
        (
            {"id": "code_1", "category": "code", "messages": [{"content": "write code"}]},
            r"messages\[0\]\.role must be a non-empty string",
        ),
        (
            {"id": "code_1", "category": "code", "messages": [{"role": 123, "content": "write code"}]},
            r"messages\[0\]\.role must be a non-empty string",
        ),
        (
            {
                "id": "code_1",
                "category": "code",
                "messages": [{"role": "usr", "content": "ignored"}, {"role": "user", "content": "write code"}],
            },
            r"messages\[0\]\.role must be one of",
        ),
        (
            {"id": "code_1", "category": "code", "messages": [{"role": "user"}]},
            r"messages\[0\]\.content must be a string",
        ),
        (
            {"id": "code_1", "category": "code", "messages": [{"role": "user", "content": "   "}]},
            "prompt text is empty",
        ),
        (
            {
                "id": "code_1",
                "category": "code",
                "messages": [{"role": "system", "content": 123}, {"role": "user", "content": "write code"}],
            },
            r"messages\[0\]\.content must be a string",
        ),
        (
            {"id": "code_1", "category": "code", "messages": [{"role": "user", "content": 123}]},
            r"messages\[0\]\.content must be a string",
        ),
    ],
)
def test_load_prompt_rows_rejects_non_string_prompt_fixture_fields(tmp_path: Path, row: object, message: str) -> None:
    prompt_path = tmp_path / "prompts.jsonl"
    prompt_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(BenchError, match=message):
        load_prompt_rows(prompt_path)


def test_load_prompt_rows_rejects_duplicate_prompt_ids(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompts.jsonl"
    rows = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "code_1", "category": "code", "prompt": "write more code"},
    ]
    prompt_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    with pytest.raises(BenchError, match=r"prompts\.jsonl:2: duplicate prompt id: code_1"):
        load_prompt_rows(prompt_path)


def _speed_claim_summary(
    *,
    true_ar_overrides: dict | None = None,
    summary_overrides: dict | None = None,
    drop_summary: tuple[str, ...] = (),
    drop_true_ar: tuple[str, ...] = (),
) -> dict:
    true_ar = {
        "available": True,
        "true_autoregressive_path": True,
        "same_prompt_suite": True,
        "same_timing_protocol": True,
        "source": "future true AR harness artifact",
        **TEST_ATTACHED_TRUE_AR_ARTIFACT,
        "repo": dict(TEST_REPO_PROVENANCE),
        "commands": list(TEST_TRUE_AR_COMMANDS),
        "protocol": dict(TEST_TRUE_AR_PROTOCOL),
        "timing_protocol": dict(TEST_TRUE_AR_TIMING_PROTOCOL),
    }
    if true_ar_overrides:
        true_ar.update(true_ar_overrides)
    for key in drop_true_ar:
        true_ar.pop(key, None)
    summary = {
        "speed_claim_eligible": True,
        **TEST_SUMMARY_ARTIFACT,
        "repo": dict(TEST_REPO_PROVENANCE),
        "commands": list(TEST_SUMMARY_COMMANDS),
        "prompts": [dict(row) for row in TEST_SUMMARY_PROMPTS],
        "categories": {"code": {"b1": {"prompts": 1}}},
        "true_ar_baseline": true_ar,
    }
    if summary_overrides:
        summary.update(summary_overrides)
    for key in drop_summary:
        summary.pop(key, None)
    return summary


def test_speed_claim_contract_rejects_verifier_derived_ar_baseline() -> None:
    summary = _speed_claim_summary(
        true_ar_overrides={
            "available": False,
            "true_autoregressive_path": False,
            "same_prompt_suite": False,
            "same_timing_protocol": False,
            "source": None,
        }
    )

    with pytest.raises(BenchError, match="true no-MTP autoregressive baseline"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_accepts_same_protocol_true_ar_baseline(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "speed-claim", accepted=[1] * 10, draft_ms=10.0)
    summary["speed_claim_eligible"] = True
    summary["performance_claim"] = True

    assert validate_speed_claim_contract(summary) is summary


def test_speed_claim_contract_rejects_non_boolean_claim_flags() -> None:
    summary = _speed_claim_summary(summary_overrides={"speed_claim_eligible": "yes"})

    with pytest.raises(BenchError, match="speed-claim summary.speed_claim_eligible must be boolean"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_performance_claim_without_speed_eligibility() -> None:
    summary = _speed_claim_summary(summary_overrides={"speed_claim_eligible": False, "performance_claim": True})

    with pytest.raises(BenchError, match="speed-claim summary performance_claim=true requires speed_claim_eligible=true"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_malformed_guarded_objective_metrics(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "speed-claim", accepted=[1] * 10, draft_ms=10.0)
    summary["speed_claim_eligible"] = True
    summary["splits"]["heldout"]["metrics"]["b1"]["decode_tok_s_weighted"] = 123.0
    summary["splits"]["heldout"]["metrics"]["b1"]["mtp_vs_true_ar_decode_ratio"] = (
        123.0 / summary["true_ar_baseline"]["splits"]["heldout"]["decode_tok_s_weighted"]
    )

    with pytest.raises(BenchError, match="speed_claim_eligible=true requires guarded objective metrics for b1"):
        validate_speed_claim_contract(summary)


@pytest.mark.parametrize("bad_label", ["b0", "b01", "banana", "1"])
def test_speed_claim_contract_rejects_noncanonical_mtp_budget_row(tmp_path: Path, bad_label: str) -> None:
    summary = _default_objective_summary(tmp_path, "speed-claim", accepted=[1] * 10, draft_ms=10.0)
    summary["speed_claim_eligible"] = True
    summary["totals"][bad_label] = dict(summary["totals"]["b1"])

    with pytest.raises(BenchError, match="positive MTP budget label"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_missing_summary_schema() -> None:
    summary = _speed_claim_summary(drop_summary=("schema",))

    with pytest.raises(BenchError, match="speed-claim summary requires schema=1"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_boolean_summary_schema() -> None:
    summary = _speed_claim_summary(summary_overrides={"schema": True})

    with pytest.raises(BenchError, match="speed-claim summary requires schema=1"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_missing_attached_true_ar_schema() -> None:
    summary = _speed_claim_summary(drop_true_ar=("artifact_schema",))

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline requires schema=1"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_boolean_attached_true_ar_schema() -> None:
    summary = _speed_claim_summary(true_ar_overrides={"artifact_schema": True})

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline requires schema=1"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_missing_prompt_metadata() -> None:
    summary = _speed_claim_summary(drop_summary=("prompts",))

    with pytest.raises(BenchError, match="speed-claim summary requires non-empty prompt metadata"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_bad_prompt_hash() -> None:
    summary = _speed_claim_summary()
    summary["prompts"][0]["prompt_sha256"] = "not-a-sha"

    with pytest.raises(BenchError, match="speed-claim summary prompt code_merge_intervals requires 64-character SHA-256 hex"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_missing_category_metadata() -> None:
    summary = _speed_claim_summary(drop_summary=("categories",))

    with pytest.raises(BenchError, match="speed-claim summary requires category summary metadata"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_prompt_category_summary_mismatch() -> None:
    summary = _speed_claim_summary(summary_overrides={"categories": {"general_en": {"b1": {"prompts": 1}}}})

    with pytest.raises(BenchError, match="speed-claim summary prompt categories do not match category summary keys"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_non_string_summary_category_key() -> None:
    summary = _speed_claim_summary(summary_overrides={"categories": {123: {"b1": {"prompts": 1}}}})

    with pytest.raises(BenchError, match="speed-claim summary categories category keys must be non-empty strings"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_empty_category_metrics() -> None:
    summary = _speed_claim_summary(summary_overrides={"categories": {"code": {}}})

    with pytest.raises(BenchError, match="speed-claim summary requires non-empty category metrics for code"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_missing_command_provenance() -> None:
    summary = _speed_claim_summary(drop_summary=("commands",))

    with pytest.raises(BenchError, match="speed-claim summary requires non-empty commands provenance"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_missing_true_ar_command_provenance() -> None:
    summary = _speed_claim_summary(drop_true_ar=("commands",))

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline requires non-empty commands provenance"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_missing_true_ar_protocol() -> None:
    summary = _speed_claim_summary(drop_true_ar=("protocol",))

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline requires true AR protocol metadata"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_eager_without_admission_metadata() -> None:
    timing = dict(TEST_TRUE_AR_TIMING_PROTOCOL)
    timing["decode_path"] = "eager_step"
    timing["graph_replay_decode"] = False
    timing["graph_steps_per_replay"] = 0
    summary = _speed_claim_summary(true_ar_overrides={"timing_protocol": timing})

    with pytest.raises(BenchError, match="graph_replay_requested"):
        validate_speed_claim_contract(summary)


@pytest.mark.parametrize("minimum,horizon", [(None, 173), (24, 17), (128, 37), (128, 127)])
def test_speed_claim_accepts_backend_admitted_eager_timing(minimum, horizon) -> None:
    timing = {
        **TEST_TRUE_AR_TIMING_PROTOCOL,
        "decode_path": "eager_step", "graph_replay_decode": False,
        "graph_steps_per_replay": 0, "graph_capture_in_decode_ms": False,
        "graph_replay_requested": True,
        "effective_decode_graph_min_replay_steps": minimum,
    }
    protocol = {**TEST_TRUE_AR_PROTOCOL, "decode_tokens": horizon}
    summary = _speed_claim_summary(true_ar_overrides={"timing_protocol": timing, "protocol": protocol})
    assert validate_attached_true_ar_timing_protocol(
        summary["true_ar_baseline"], label="test baseline",
    ) == timing


@pytest.mark.parametrize("patch", [
    {"graph_replay_requested": False},
    {"effective_decode_graph_min_replay_steps": 5},
    {"effective_decode_graph_min_replay_steps": True},
    {"effective_decode_graph_min_replay_steps": 0},
    {"graph_replay_decode": True},
    {"graph_steps_per_replay": 1},
    {"graph_capture_in_decode_ms": True},
    {"effective_decode_repack": False},
])
def test_speed_claim_rejects_diagnostic_or_inconsistent_eager_timing(patch) -> None:
    timing = {
        **TEST_TRUE_AR_TIMING_PROTOCOL,
        "decode_path": "eager_step", "graph_replay_decode": False,
        "graph_steps_per_replay": 0, "graph_capture_in_decode_ms": False,
        "graph_replay_requested": True,
        "effective_decode_graph_min_replay_steps": 128,
        **patch,
    }
    summary = _speed_claim_summary(true_ar_overrides={"timing_protocol": timing})
    with pytest.raises(BenchError):
        validate_attached_true_ar_timing_protocol(summary["true_ar_baseline"], label="test baseline")


def test_speed_claim_accepts_eager_production_baseline_end_to_end(tmp_path) -> None:
    summary = _default_objective_summary(tmp_path, "eager", accepted=[1] * 10, draft_ms=10.0)
    summary["speed_claim_eligible"] = True
    summary["performance_claim"] = True
    summary["true_ar_baseline"]["timing_protocol"].update({
        "decode_path": "eager_step", "graph_replay_decode": False,
        "graph_steps_per_replay": 0, "graph_capture_in_decode_ms": False,
        "graph_replay_requested": True,
        "effective_decode_graph_min_replay_steps": 24,
    })
    assert validate_speed_claim_contract(summary) is summary
    assert objective_metrics_for_budget(summary, "b1")["true_ar_timing_protocol"]["decode_path"] == "eager_step"


def test_speed_claim_rejects_graph_timing_that_excludes_capture() -> None:
    timing = {**TEST_TRUE_AR_TIMING_PROTOCOL, "graph_capture_in_decode_ms": False}
    summary = _speed_claim_summary(true_ar_overrides={"timing_protocol": timing})
    with pytest.raises(BenchError, match="graph_capture_in_decode_ms"):
        validate_attached_true_ar_timing_protocol(summary["true_ar_baseline"], label="test baseline")


def test_speed_claim_contract_rejects_true_ar_without_effective_gemv_decode() -> None:
    timing = dict(TEST_TRUE_AR_TIMING_PROTOCOL)
    timing["effective_use_gemv_decode"] = False
    summary = _speed_claim_summary(true_ar_overrides={"timing_protocol": timing})

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline requires timing_protocol.effective_use_gemv_decode=True"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_attached_protocol_without_quant() -> None:
    protocol = dict(TEST_TRUE_AR_PROTOCOL)
    del protocol["quant_normalized"]
    summary = _speed_claim_summary(true_ar_overrides={"protocol": protocol})

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline protocol metadata requires non-empty quant_normalized"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_attached_protocol_without_decode_tokens() -> None:
    protocol = dict(TEST_TRUE_AR_PROTOCOL)
    del protocol["decode_tokens"]
    summary = _speed_claim_summary(true_ar_overrides={"protocol": protocol})

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline protocol metadata requires positive decode_tokens"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_boolean_repo_untracked_count() -> None:
    repo = dict(TEST_REPO_PROVENANCE)
    repo["git_untracked_count"] = True
    summary = _speed_claim_summary(summary_overrides={"repo": repo})

    with pytest.raises(BenchError, match="speed-claim summary repo provenance git_untracked_count must be a non-negative integer or null"):
        validate_speed_claim_contract(summary)


def test_speed_claim_contract_rejects_boolean_attached_protocol_count() -> None:
    protocol = dict(TEST_TRUE_AR_PROTOCOL)
    protocol["prompt_count"] = True
    summary = _speed_claim_summary(true_ar_overrides={"protocol": protocol})

    with pytest.raises(BenchError, match="speed-claim true_ar_baseline protocol metadata requires positive prompt_count"):
        validate_speed_claim_contract(summary)


def _write_true_ar_baseline(
    path: Path,
    rows: list[dict],
    *,
    prompt_text_by_id: dict[str, str],
    same_prompt_suite: bool | None = True,
    include_repo: bool = True,
    include_prompt_hashes: bool = True,
    include_row_hashes: bool = True,
    include_finite_logits: bool = True,
    include_row_warmup_tokens: bool = True,
    include_commands: bool = True,
    model: str = TEST_MODEL,
    prompt_file: str = TEST_PROMPTS,
    prompt_count: int | None = None,
    decode_tokens: object = 10,
    warmup_decode_tokens: object = 1,
    quant: str | None = "UD-Q4_K_M GGUF",
    status: str | None = "complete",
    schema: int | None = 1,
    kind: str | None = "hipengine_gguf_true_ar_category_baseline",
) -> None:
    prompt_hashes = {str(prompt_id): prompt_sha256(text) for prompt_id, text in prompt_text_by_id.items()}
    metric_rows = []
    for row in rows:
        row_copy = dict(row)
        prompt_id = str(row_copy.get("id") or row_copy.get("prompt_id") or "")
        if include_row_hashes and prompt_id in prompt_hashes:
            row_copy.setdefault("prompt_sha256", prompt_hashes[prompt_id])
        if include_finite_logits:
            row_copy.setdefault("finite_final_logits", True)
        if include_row_warmup_tokens and isinstance(warmup_decode_tokens, int):
            row_copy.setdefault("warmup_decode_tokens", warmup_decode_tokens)
        metric_rows.append(row_copy)
    payload = {
        "true_autoregressive_path": True,
        "same_timing_protocol": True,
        "model": model,
        "prompt_file": prompt_file,
        "prompt_count": len(prompt_text_by_id) if prompt_count is None else prompt_count,
        "timing_protocol": dict(TEST_TRUE_AR_TIMING_PROTOCOL),
        "prompt_metrics": metric_rows,
    }
    if status is not None:
        payload["status"] = status
    if schema is not None:
        payload["schema"] = schema
    if kind is not None:
        payload["kind"] = kind
    if quant is not None:
        payload["quant"] = quant
    if decode_tokens is not None:
        payload["decode_tokens"] = decode_tokens
    if warmup_decode_tokens is not None:
        payload["warmup_decode_tokens"] = warmup_decode_tokens
    if include_prompt_hashes:
        payload["prompt_hashes"] = prompt_hashes
    if include_commands:
        payload["commands"] = list(TEST_TRUE_AR_COMMANDS)
    if include_repo:
        payload["repo"] = repo_provenance()
    if same_prompt_suite is not None:
        payload["same_prompt_suite"] = same_prompt_suite
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def test_category_summary_attaches_valid_true_ar_baseline(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "general_1", "category": "general_en", "prompt": "explain"},
    ]
    _write_true_ar_baseline(
        baseline_path,
        [
            {"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0},
            {"id": "general_1", "category": "general_en", "output_tokens": 10, "decode_ms": 100.0},
        ],
        prompt_text_by_id={row["id"]: row["prompt"] for row in prompts},
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    raw = {
        1: [
            _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
            _row("general_1", "general_en", output=20, accepted=2, drafts=2, ar_ms=200.0, draft_ms=20.0),
        ]
    }

    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=list(TEST_SUMMARY_COMMANDS))

    assert summary["speed_claim_eligible"] is False
    assert summary["true_ar_comparison_available"] is True
    assert "not a retained speed claim" in summary["promotion_blocker"]
    assert summary["true_ar_baseline"]["available"] is True
    assert summary["true_ar_baseline"]["same_prompt_suite"] is True
    assert summary["true_ar_baseline"]["same_timing_protocol"] is True
    assert summary["true_ar_baseline"]["artifact_schema"] == 1
    assert summary["true_ar_baseline"]["artifact_kind"] == "hipengine_gguf_true_ar_category_baseline"
    assert summary["true_ar_baseline"]["repo"] == summary["repo"]
    assert summary["true_ar_baseline"]["protocol"]["model"] == TEST_MODEL
    assert summary["true_ar_baseline"]["protocol"]["quant"] == "UD-Q4_K_M GGUF"
    assert summary["true_ar_baseline"]["protocol"]["quant_normalized"] == "UD-Q4_K_M GGUF"
    assert summary["true_ar_baseline"]["protocol"]["prompt_file"] == TEST_PROMPTS
    assert summary["true_ar_baseline"]["protocol"]["prompt_count"] == 2
    assert summary["true_ar_baseline"]["timing_protocol"] == TEST_TRUE_AR_TIMING_PROTOCOL
    assert summary["true_ar_baseline"]["totals"]["decode_tok_s_weighted"] == 100.0
    assert summary["objective_metrics_available"] is False
    assert "heldout coverage" in summary["objective_metrics_blocker"]
    assert summary["objectives"] == {}
    assert summary["totals"]["b1"]["true_ar_decode_tok_s_weighted"] == 100.0
    assert summary["totals"]["b1"]["mtp_vs_true_ar_decode_ratio"] == pytest.approx((30.0 / 330.0 * 1000.0) / 100.0)
    assert summary["categories"]["code"]["b1"]["mtp_vs_true_ar_decode_ratio"] == pytest.approx((10.0 / 110.0 * 1000.0) / 100.0)


@pytest.mark.parametrize("minimum,horizon", [(None, 173), (24, 23), (24, 24), (24, 37), (128, 127), (128, 128)])
def test_artifact_builder_routes_attach_to_category_summary(tmp_path, minimum, horizon) -> None:
    prompts = [{"id": "p", "category": "code", "prompt": "write code"}]
    graph = minimum is not None and horizon >= minimum
    args = SimpleNamespace(
        model=TEST_MODEL, prompts=TEST_PROMPTS, cycles=1, raw_root="/tmp/raw",
        decode_tokens=horizon, warmup_decode_tokens=1,
        decode_repack=True, use_gemv_decode=True, use_wmma_prefill=True,
        graph_replay_decode=True,
    )
    metrics = [{
        "id": "p", "category": "code", "output_tokens": horizon,
        "decode_ms": 100.0, "warmup_decode_tokens": 1, "finite_final_logits": True,
        "graph_replay_decode": graph, "graph_steps_per_replay": 1 if graph else 0,
        "graph_replay_min_steps": minimum,
    }]
    artifact = build_true_ar_artifact(args=args, prompts=prompts, prompt_metrics=metrics, commands=["cmd"])
    # These effective kernel fields come from the resident session in main().
    artifact["timing_protocol"].update({
        "effective_decode_repack": True, "effective_use_gemv_decode": True,
        "effective_use_wmma_prefill": True,
    })
    baseline = tmp_path / "true-ar.json"
    baseline.write_text(json.dumps(artifact), encoding="utf-8")
    args.true_ar_baseline_json = baseline
    raw = {1: [_row("p", "code", output=horizon, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}
    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=list(TEST_SUMMARY_COMMANDS))
    assert summary["true_ar_comparison_available"] is True
    assert summary["true_ar_baseline"]["timing_protocol"] == {
        **TEST_TRUE_AR_TIMING_PROTOCOL,
        "decode_path": "graph_replay" if graph else "eager_step",
        "graph_replay_decode": graph, "graph_steps_per_replay": 1 if graph else 0,
        "graph_capture_in_decode_ms": graph, "graph_replay_requested": True,
        "effective_decode_graph_min_replay_steps": minimum,
    }


def test_artifact_builder_does_not_invent_missing_graph_capability() -> None:
    args = SimpleNamespace(model=TEST_MODEL, prompts=TEST_PROMPTS, decode_tokens=17, warmup_decode_tokens=1)
    prompts = [{"id": "p", "category": "code", "prompt": "x"}]
    metrics = [{"id": "p", "category": "code", "output_tokens": 17, "decode_ms": 100.0}]
    artifact = build_true_ar_artifact(args=args, prompts=prompts, prompt_metrics=metrics, commands=["cmd"])
    assert "effective_decode_graph_min_replay_steps" not in artifact["timing_protocol"]


def test_artifact_builder_rejects_conflicting_graph_capability() -> None:
    args = SimpleNamespace(model=TEST_MODEL, prompts=TEST_PROMPTS, decode_tokens=17, warmup_decode_tokens=1)
    prompts = [{"id": str(i), "category": "code", "prompt": "x"} for i in range(2)]
    metrics = [
        {"id": str(i), "category": "code", "output_tokens": 17, "decode_ms": 100.0, "graph_replay_min_steps": floor}
        for i, floor in enumerate((24, 128))
    ]
    with pytest.raises(BenchError, match="share one backend graph replay minimum"):
        build_true_ar_artifact(args=args, prompts=prompts, prompt_metrics=metrics, commands=["cmd"])


def _default_objective_summary(
    tmp_path: Path,
    name: str,
    *,
    accepted: list[int],
    draft_ms: float,
    true_ar_name: str = "shared",
    drafts: list[int] | None = None,
    budgets: tuple[int, ...] = (1,),
) -> dict:
    prompts = load_prompt_rows(DEFAULT_PROMPTS)
    assert [row["id"] for row in prompts] == list(DEFAULT_FULL_PROMPT_IDS)
    assert len(accepted) == len(prompts)
    if drafts is not None:
        assert len(drafts) == len(prompts)
    baseline_path = tmp_path / f"{true_ar_name}-true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [
            {"id": row["id"], "category": row["category"], "output_tokens": 10, "decode_ms": 100.0}
            for row in prompts
        ],
        prompt_text_by_id={row["id"]: row["prompt"] for row in prompts},
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    def budget_row(budget: int, index: int, row: dict, accepted_count: int) -> dict:
        row_accepted = accepted_count if budget == 1 else min(accepted_count, budget)
        if drafts is None:
            row_drafts = max(accepted_count, 1) if budget == 1 else max(row_accepted, budget)
        else:
            row_drafts = max(drafts[index], row_accepted)
        return _row(
            row["id"],
            row["category"],
            output=10,
            accepted=row_accepted,
            drafts=row_drafts,
            ar_ms=100.0,
            draft_ms=draft_ms * budget,
        )

    raw = {
        budget: [
            budget_row(budget, index, row, acc)
            for index, (row, acc) in enumerate(zip(prompts, accepted, strict=True))
        ]
        for budget in budgets
    }
    commands = [
        f"python3 scripts/gguf_mtp_category_bench.py --budgets {','.join(str(budget) for budget in budgets)} --output summary.json"
    ]
    return build_summary(args=args, prompts=prompts, raw=raw, commands=commands)


def test_objective_metrics_for_budget_requires_full_default_suite(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], draft_ms=10.0)

    metrics = objective_metrics_for_budget(summary, 1)

    assert summary["objective_metrics_available"] is True
    assert summary["objective_metrics_blocker"] is None
    assert summary["objectives"]["b1"] == metrics
    assert metrics["budget"] == "b1"
    assert metrics["true_ar_comparison_available"] is True
    assert metrics["speed_claim_eligible"] is False
    assert metrics["performance_claim"] is False
    assert metrics["summary_artifact"] == {"schema": 1, "kind": "hipengine_gguf_mtp_category_matrix"}
    assert metrics["true_ar_artifact"] == {"schema": 1, "kind": "hipengine_gguf_true_ar_category_baseline"}
    assert metrics["summary_commands"] == TEST_SUMMARY_COMMANDS
    assert metrics["true_ar_commands"] == TEST_TRUE_AR_COMMANDS
    assert metrics["summary_prompts"]["prompt_count"] == 10
    assert metrics["summary_prompts"]["prompt_ids"] == list(DEFAULT_FULL_PROMPT_IDS)
    assert metrics["summary_prompts"]["prompt_hashes"]["code_merge_intervals"] == prompt_sha256(load_prompt_rows(DEFAULT_PROMPTS)[0]["prompt"])
    assert metrics["summary_prompts"]["prompt_categories"]["code_merge_intervals"] == "code"
    assert metrics["summary_prompts"]["prompt_chars"]["code_merge_intervals"] == len(load_prompt_rows(DEFAULT_PROMPTS)[0]["prompt"])
    assert metrics["summary_categories"] == {"code": 4, "general_en": 2, "general_ja": 2, "mixed_ja_en": 2}
    assert metrics["category_metrics"]["code"]["prompts"] == 4
    assert metrics["category_metrics"]["code"]["total_output_tokens"] == 40
    assert metrics["category_metrics"]["code"]["accepted_per_output"] == pytest.approx(10 / 40)
    assert metrics["category_metrics"]["code"]["decode_ms"] == pytest.approx(440.0)
    assert metrics["summary_totals"]["prompts"] == 10
    assert metrics["summary_totals"]["total_output_tokens"] == 100
    assert metrics["summary_totals"]["total_accepted"] == 55
    assert metrics["summary_totals"]["total_drafts"] == 55
    assert metrics["summary_totals"]["decode_ms"] == pytest.approx(1100.0)
    assert metrics["summary_totals"]["decode_tok_s_weighted"] == pytest.approx(100.0 / 1100.0 * 1000.0)
    assert metrics["true_ar_totals"]["prompts"] == 10
    assert metrics["true_ar_totals"]["total_output_tokens"] == 100
    assert metrics["true_ar_totals"]["decode_tok_s_weighted"] == pytest.approx(100.0)
    assert metrics["true_ar_protocol"]["model"] == TEST_MODEL
    assert metrics["true_ar_protocol"]["quant"] == "UD-Q4_K_M GGUF"
    assert metrics["true_ar_protocol"]["quant_normalized"] == "UD-Q4_K_M GGUF"
    assert metrics["true_ar_protocol"]["prompt_file"] == TEST_PROMPTS
    assert metrics["true_ar_protocol"]["prompt_count"] == 10
    assert metrics["true_ar_timing_protocol"] == TEST_TRUE_AR_TIMING_PROTOCOL
    assert metrics["full"]["accepted_per_output"] == pytest.approx(55 / 100)
    assert metrics["full"]["draft_acceptance"] == pytest.approx(1.0)
    assert metrics["full"]["decode_ms"] == pytest.approx(1100.0)
    assert metrics["full"]["mtp_vs_true_ar_decode_ratio"] == pytest.approx((100.0 / 1100.0 * 1000.0) / 100.0)
    assert metrics["train"]["prompts"] == 6
    assert metrics["train"]["accepted_per_output"] == pytest.approx(27 / 60)
    assert metrics["heldout"]["prompts"] == 4
    assert metrics["heldout"]["accepted_per_output"] == pytest.approx(28 / 40)
    assert metrics["heldout_ids"] == [
        "code_markdown_table",
        "general_en_explain",
        "general_ja_explain",
        "mixed_ja_en_review",
    ]


def test_objective_metrics_populates_b1_b2_b3_for_iteration_guard(tmp_path: Path) -> None:
    summary = _default_objective_summary(
        tmp_path,
        "summary-b123",
        accepted=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        draft_ms=10.0,
        budgets=(1, 2, 3),
    )

    assert summary["objective_metrics_available"] is True
    assert sorted(summary["objectives"]) == ["b1", "b2", "b3"]
    b1 = objective_metrics_for_budget(summary, "b1")
    b2 = objective_metrics_for_budget(summary, "b2")
    b3 = objective_metrics_for_budget(summary, "b3")

    assert b1["budget"] == "b1"
    assert b2["budget"] == "b2"
    assert b3["budget"] == "b3"
    assert b1["summary_commands"] == ["python3 scripts/gguf_mtp_category_bench.py --budgets 1,2,3 --output summary.json"]
    assert b2["summary_totals"]["total_drafts"] == 20
    assert b3["summary_totals"]["total_drafts"] == 30
    assert b2["full"]["draft_acceptance"] == pytest.approx(19 / 20)
    assert b3["full"]["draft_acceptance"] == pytest.approx(27 / 30)


@pytest.mark.parametrize("budget_label", [0, True, "0", "b0", "b01", "banana", "off"])
def test_objective_metrics_for_budget_rejects_noncanonical_budget_label(tmp_path: Path, budget_label: str | int) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)

    with pytest.raises(BenchError, match="objective budget must be a positive MTP budget label like b5"):
        objective_metrics_for_budget(summary, budget_label)


def test_objective_metrics_for_budget_canonicalizes_numeric_string_budget(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)

    metrics = objective_metrics_for_budget(summary, "01")

    assert metrics["budget"] == "b1"


def test_objective_metrics_for_budget_rejects_non_string_contract_prompt_id(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["contract"]["train_ids"][0] = True

    with pytest.raises(BenchError, match=r"splits.contract.train_ids\[0\] must be a non-empty string"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_blank_contract_prompt_id(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["contract"]["train_ids"][0] = "   "

    with pytest.raises(BenchError, match=r"splits.contract.train_ids\[0\] must be a non-empty string"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_string_split_prompt_id(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["train"]["prompt_ids"] = list(summary["splits"]["train"]["prompt_ids"])
    summary["splits"]["train"]["prompt_ids"][0] = True

    with pytest.raises(BenchError, match=r"splits.train.prompt_ids\[0\] must be a non-empty string"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_blank_split_prompt_id(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["train"]["prompt_ids"] = list(summary["splits"]["train"]["prompt_ids"])
    summary["splits"]["train"]["prompt_ids"][0] = "   "

    with pytest.raises(BenchError, match=r"splits.train.prompt_ids\[0\] must be a non-empty string"):
        objective_metrics_for_budget(summary, "b1")


def test_populate_objective_metrics_rejects_unexpected_total_label(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["totals"]["banana"] = dict(summary["totals"]["b1"])

    populate_objective_metrics(summary)

    assert summary["objective_metrics_available"] is False
    assert "positive MTP budget label" in summary["objective_metrics_blocker"]
    assert summary["objectives"] == {}


def test_objective_metrics_for_budget_rejects_float_token_count(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["totals"]["b1"]["total_output_tokens"] = 100.5

    with pytest.raises(BenchError, match="objective metrics require positive integer summary totals.b1.total_output_tokens"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_string_scalar_metric(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["totals"]["b1"]["accepted_per_output"] = "0.1"

    with pytest.raises(BenchError, match="objective metrics require finite non-negative summary totals.b1.accepted_per_output"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_boolean_scalar_metric(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["train"]["metrics"]["b1"]["decode_ms"] = True

    with pytest.raises(BenchError, match="objective metrics require finite non-negative train.b1.decode_ms"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_boolean_prompt_count(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["train"]["metrics"]["b1"]["prompts"] = True

    with pytest.raises(BenchError, match="objective metrics require positive integer train.b1.prompts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_boolean_claim_flags(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["performance_claim"] = "yes"

    with pytest.raises(BenchError, match="objective summary.performance_claim must be boolean"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_performance_claim_without_speed_eligibility(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["performance_claim"] = True

    with pytest.raises(BenchError, match="objective summary performance_claim=true requires speed_claim_eligible=true"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_allows_performance_claim_when_speed_eligible(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["speed_claim_eligible"] = True
    summary["performance_claim"] = True

    metrics = objective_metrics_for_budget(summary, "b1")

    assert metrics["speed_claim_eligible"] is True
    assert metrics["performance_claim"] is True


def test_objective_metrics_for_budget_rejects_missing_summary_schema(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["schema"]

    with pytest.raises(BenchError, match="objective summary requires schema=1"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_wrong_summary_kind(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["kind"] = "legacy_mtp_summary"

    with pytest.raises(BenchError, match="objective summary requires kind='hipengine_gguf_mtp_category_matrix'"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_attached_true_ar_schema(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["true_ar_baseline"]["artifact_schema"]
    summary["objectives"] = {}

    with pytest.raises(BenchError, match="attached true_ar_baseline requires schema=1"):
        objective_metrics_for_budget(summary, "b1")


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        ("true_autoregressive_path", "objective metrics require attached true_ar_baseline.true_autoregressive_path=true"),
        ("same_prompt_suite", "objective metrics require attached true_ar_baseline.same_prompt_suite=true"),
        ("same_timing_protocol", "objective metrics require attached true_ar_baseline.same_timing_protocol=true"),
    ],
)
def test_objective_metrics_for_budget_rejects_attached_true_ar_flag_not_true(
    tmp_path: Path,
    flag: str,
    message: str,
) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"][flag] = False
    summary["objectives"] = {}

    with pytest.raises(BenchError, match=message):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_summary_prompt_metadata(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["prompts"]

    with pytest.raises(BenchError, match="objective summary requires non-empty prompt metadata"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_bad_summary_prompt_hash(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["prompts"][0]["prompt_sha256"] = "0" * 63

    with pytest.raises(BenchError, match="objective summary prompt code_merge_intervals requires 64-character SHA-256 hex"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_blank_summary_prompt_id(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["prompts"][0]["id"] = "   "

    with pytest.raises(BenchError, match=r"objective summary prompts\[0\] requires non-empty id"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_blank_summary_prompt_category(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["prompts"][0]["category"] = "   "

    with pytest.raises(BenchError, match="objective summary prompt code_merge_intervals requires non-empty category"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_summary_prompt_id_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["prompts"][0]["id"] = "renamed_prompt"

    with pytest.raises(BenchError, match="objective summary prompt ids must match splits.contract.full_ids"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_default_prompt_hash_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["prompts"][0]["prompt_sha256"] = prompt_sha256("changed prompt text")

    with pytest.raises(BenchError, match="objective metrics require prompt code_merge_intervals hash to match the default prompt fixture"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_default_prompt_length_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["prompts"][0]["prompt_chars"] += 1

    with pytest.raises(BenchError, match="objective metrics require prompt code_merge_intervals length to match the default prompt fixture"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_default_prompt_category_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    by_id = {row["id"]: row for row in summary["prompts"]}
    by_id["code_merge_intervals"]["category"] = "general_en"
    by_id["general_en_plan"]["category"] = "code"

    with pytest.raises(BenchError, match="objective metrics require prompt code_merge_intervals category to match the default prompt fixture"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_summary_category_metadata(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["categories"]

    with pytest.raises(BenchError, match="objective summary requires category summary metadata"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_prompt_category_summary_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"] = {"code": summary["categories"]["code"]}

    with pytest.raises(BenchError, match="objective summary prompt categories do not match category summary keys"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_category_budget_row(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["categories"]["code"]["b1"]

    with pytest.raises(BenchError, match="objective summary category code requires b1 metrics"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_prompt_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"]["general_en"]["b1"]["prompts"] = 3

    with pytest.raises(BenchError, match="objective summary category general_en.b1.prompts must match prompt metadata"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_missing_scalar_field(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["categories"]["code"]["b1"]["accepted_per_output"]

    with pytest.raises(BenchError, match="objective summary category code.b1 missing fields"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_missing_count_field(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["categories"]["code"]["b1"]["total_output_tokens"]

    with pytest.raises(BenchError, match="objective summary category code.b1 missing fields"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_acceptance_over_one(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"]["general_ja"]["b1"]["draft_acceptance"] = 1.01

    with pytest.raises(BenchError, match="objective metrics require 0<= objective summary category general_ja.b1.draft_acceptance <=1"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_negative_true_ar_ratio(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"]["mixed_ja_en"]["b1"]["mtp_vs_true_ar_decode_ratio"] = -0.01

    with pytest.raises(BenchError, match="objective metrics require finite non-negative objective summary category mixed_ja_en.b1.mtp_vs_true_ar_decode_ratio"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_accepted_per_output_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"]["code"]["b1"]["accepted_per_output"] = 0.99

    with pytest.raises(BenchError, match="objective summary category code.b1.accepted_per_output to match category counts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_draft_acceptance_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"]["general_en"]["b1"]["draft_acceptance"] = 0.01

    with pytest.raises(BenchError, match="objective summary category general_en.b1.draft_acceptance to match category counts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_accepted_exceeds_drafts(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"]["mixed_ja_en"]["b1"]["total_drafts"] = 1

    with pytest.raises(BenchError, match="objective summary category mixed_ja_en.b1.total_accepted <= total_drafts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_true_ar_category(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["true_ar_baseline"]["categories"]["code"]

    with pytest.raises(BenchError, match="objective metrics require attached true_ar_baseline.categories to match summary categories"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_category_prompt_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["categories"]["general_en"]["prompts"] = 3

    with pytest.raises(BenchError, match="objective metrics require attached true_ar_baseline.categories.general_en.prompts to match prompt metadata"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_positive_true_ar_category_tps(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["categories"]["general_ja"]["decode_tok_s_weighted"] = 0.0

    with pytest.raises(BenchError, match="objective metrics require positive attached true_ar_baseline.categories.general_ja.decode_tok_s_weighted"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_true_ar_ratio_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["categories"]["mixed_ja_en"]["b1"]["mtp_vs_true_ar_decode_ratio"] = 123.0

    with pytest.raises(BenchError, match="objective metrics require category mixed_ja_en.b1.mtp_vs_true_ar_decode_ratio to match attached true_ar_baseline.categories.mixed_ja_en"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_category_mtp_tps_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    category_row = summary["categories"]["code"]["b1"]
    category_row["decode_tok_s_weighted"] = 123.0
    category_row["mtp_vs_true_ar_decode_ratio"] = 123.0 / summary["true_ar_baseline"]["categories"]["code"]["decode_tok_s_weighted"]

    with pytest.raises(BenchError, match="objective summary category code.b1.decode_tok_s_weighted to match output/decode_ms"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_summary_total_budget_row(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["totals"]["b1"]

    with pytest.raises(BenchError, match="objective metrics require summary totals.b1"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_summary_total_ratio_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["totals"]["b1"]["accepted_per_output"] = 0.99

    with pytest.raises(BenchError, match="summary totals.b1.accepted_per_output to match total counts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_summary_total_full_split_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["totals"]["b1"]["prompts"] = 9

    with pytest.raises(BenchError, match="summary totals.b1 counts to match splits.full"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_summary_total_category_sum_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    category_row = summary["categories"]["code"]["b1"]
    category_row["total_output_tokens"] += 10
    category_row["accepted_per_output"] = category_row["total_accepted"] / category_row["total_output_tokens"]
    category_row["decode_ms"] = 1000.0 * category_row["total_output_tokens"] / category_row["decode_tok_s_weighted"]

    with pytest.raises(BenchError, match="summary totals.b1 counts to match category sums"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_summary_total_true_ar_tps_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["totals"]["b1"]["true_ar_decode_tok_s_weighted"] = 101.0

    with pytest.raises(BenchError, match="summary totals.b1.true_ar_decode_tok_s_weighted to match attached true-AR totals"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_summary_total_mtp_tps_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["totals"]["b1"]["decode_tok_s_weighted"] = 123.0
    summary["totals"]["b1"]["mtp_vs_true_ar_decode_ratio"] = 123.0 / summary["true_ar_baseline"]["totals"]["decode_tok_s_weighted"]

    with pytest.raises(BenchError, match="summary totals.b1.decode_tok_s_weighted to match output/decode_ms"):
        objective_metrics_for_budget(summary, "b1")



def test_objective_metrics_for_budget_rejects_missing_true_ar_totals(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["true_ar_baseline"]["totals"]

    with pytest.raises(BenchError, match="objective metrics require attached true_ar_baseline.totals"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_total_tps_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["totals"]["decode_tok_s_weighted"] = 123.0

    with pytest.raises(BenchError, match="totals.decode_tok_s_weighted to match output/decode_ms"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_split_tps_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["splits"]["train"]["decode_tok_s_weighted"] = 123.0

    with pytest.raises(BenchError, match="splits.train.decode_tok_s_weighted to match output/decode_ms"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_split_output_count_not_matching_decode_tokens(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    train_true_ar = summary["true_ar_baseline"]["splits"]["train"]
    heldout_true_ar = summary["true_ar_baseline"]["splits"]["heldout"]
    train_true_ar["total_output_tokens"] += 10
    heldout_true_ar["total_output_tokens"] -= 10
    for split_name in ("train", "heldout"):
        true_ar_split = summary["true_ar_baseline"]["splits"][split_name]
        true_ar_split["decode_tok_s_weighted"] = 1000.0 * true_ar_split["total_output_tokens"] / true_ar_split["decode_ms"]
        mtp_split = summary["splits"][split_name]["metrics"]["b1"]
        mtp_split["mtp_vs_true_ar_decode_ratio"] = mtp_split["decode_tok_s_weighted"] / true_ar_split["decode_tok_s_weighted"]

    with pytest.raises(BenchError, match=r"attached true_ar_baseline\.splits\.train\.total_output_tokens to match prompts\*protocol\.decode_tokens"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_split_partition_decode_ms_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    true_ar_train = summary["true_ar_baseline"]["splits"]["train"]
    true_ar_train["decode_ms"] += 10.0
    true_ar_train["decode_tok_s_weighted"] = 1000.0 * true_ar_train["total_output_tokens"] / true_ar_train["decode_ms"]
    split_row = summary["splits"]["train"]["metrics"]["b1"]
    split_row["mtp_vs_true_ar_decode_ratio"] = split_row["decode_tok_s_weighted"] / true_ar_train["decode_tok_s_weighted"]

    with pytest.raises(BenchError, match="attached true_ar_baseline.splits.decode_ms train\\+heldout sum to match full"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_category_tps_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    category_row = summary["categories"]["code"]["b1"]
    summary["true_ar_baseline"]["categories"]["code"]["decode_tok_s_weighted"] = 123.0
    category_row["mtp_vs_true_ar_decode_ratio"] = category_row["decode_tok_s_weighted"] / 123.0

    with pytest.raises(BenchError, match="categories.code.decode_tok_s_weighted to match output/decode_ms"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_string_true_ar_category_key(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    true_ar_categories = summary["true_ar_baseline"]["categories"]
    true_ar_categories[123] = true_ar_categories.pop("code")

    with pytest.raises(BenchError, match="attached true_ar_baseline.categories category keys must be non-empty strings"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_total_full_split_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    totals = summary["true_ar_baseline"]["totals"]
    totals["prompts"] = 9
    totals["total_output_tokens"] = 90
    totals["decode_tok_s_weighted"] = 1000.0 * totals["total_output_tokens"] / totals["decode_ms"]

    with pytest.raises(BenchError, match="true_ar_baseline.totals to match splits.full counts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_total_category_decode_ms_sum_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    true_ar_category = summary["true_ar_baseline"]["categories"]["code"]
    true_ar_category["decode_ms"] += 10.0
    true_ar_category["decode_tok_s_weighted"] = 1000.0 * true_ar_category["total_output_tokens"] / true_ar_category["decode_ms"]
    category_row = summary["categories"]["code"]["b1"]
    category_row["mtp_vs_true_ar_decode_ratio"] = category_row["decode_tok_s_weighted"] / true_ar_category["decode_tok_s_weighted"]

    with pytest.raises(BenchError, match="true_ar_baseline.totals.decode_ms to match category sum"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_default_heldout_contract(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["contract"]["heldout_ids"] = [
        "code_topological_sort",
        "general_en_explain",
        "general_ja_explain",
        "mixed_ja_en_review",
    ]

    with pytest.raises(BenchError, match="objective metrics require the fixed default heldout prompt IDs"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_default_train_complement(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["contract"]["train_ids"] = list(summary["splits"]["contract"]["train_ids"][:-1])

    with pytest.raises(BenchError, match="objective metrics require train prompt IDs to be the default full-minus-heldout complement"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_forged_full_default_contract(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["contract"]["full_ids"] = list(reversed(summary["splits"]["contract"]["full_ids"]))
    summary["prompts"] = list(reversed(summary["prompts"]))

    with pytest.raises(BenchError, match="objective metrics require splits.contract.full_ids to match the default full prompt order"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_split_prompt_ids(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["splits"]["full"]["prompt_ids"]

    with pytest.raises(BenchError, match="splits.full.prompt_ids requires a non-empty prompt id list"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_split_prompt_id_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["heldout"]["prompt_ids"] = list(summary["splits"]["train"]["prompt_ids"])

    with pytest.raises(BenchError, match="objective metrics require splits.heldout.prompt_ids to match splits.contract.heldout_ids"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_finite_scalar_metric(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["full"]["metrics"]["b1"]["accepted_per_output"] = float("nan")

    with pytest.raises(BenchError, match="objective metrics require finite non-negative full.b1.accepted_per_output"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_negative_scalar_metric(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["heldout"]["metrics"]["b1"]["mtp_vs_true_ar_decode_ratio"] = -0.01

    with pytest.raises(BenchError, match="objective metrics require finite non-negative heldout.b1.mtp_vs_true_ar_decode_ratio"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_accepted_per_output_over_one(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["full"]["metrics"]["b1"]["accepted_per_output"] = 1.01

    with pytest.raises(BenchError, match="objective metrics require 0<= full.b1.accepted_per_output <=1"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_draft_acceptance_over_one(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["heldout"]["metrics"]["b1"]["draft_acceptance"] = 1.01

    with pytest.raises(BenchError, match="objective metrics require 0<= heldout.b1.draft_acceptance <=1"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_positive_prompt_count(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["train"]["metrics"]["b1"]["prompts"] = 0

    with pytest.raises(BenchError, match="objective metrics require positive integer train.b1.prompts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_split_count_field(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["splits"]["train"]["metrics"]["b1"]["total_output_tokens"]

    with pytest.raises(BenchError, match="objective metrics missing .*total_output_tokens.* for train.b1"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_split_accepted_per_output_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["heldout"]["metrics"]["b1"]["accepted_per_output"] = 0.01

    with pytest.raises(BenchError, match="objective metrics require heldout.b1.accepted_per_output to match split counts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_split_draft_acceptance_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["train"]["metrics"]["b1"]["draft_acceptance"] = 0.01

    with pytest.raises(BenchError, match="objective metrics require train.b1.draft_acceptance to match split counts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_split_mtp_tps_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    row = summary["splits"]["train"]["metrics"]["b1"]
    row["decode_tok_s_weighted"] = 123.0
    row["mtp_vs_true_ar_decode_ratio"] = 123.0 / summary["true_ar_baseline"]["splits"]["train"]["decode_tok_s_weighted"]

    with pytest.raises(BenchError, match="train.b1.decode_tok_s_weighted to match output/decode_ms"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_mtp_split_partition_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    row = summary["splits"]["train"]["metrics"]["b1"]
    row["total_accepted"] -= 1
    row["accepted_per_output"] = row["total_accepted"] / row["total_output_tokens"]
    row["draft_acceptance"] = row["total_accepted"] / row["total_drafts"]

    with pytest.raises(BenchError, match="MTP splits.b1.total_accepted train\\+heldout sum to match full"):
        objective_metrics_for_budget(summary, "b1")



def test_objective_metrics_for_budget_rejects_split_accepted_exceeds_drafts(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["train"]["metrics"]["b1"]["total_drafts"] = 1

    with pytest.raises(BenchError, match="objective metrics require train.b1.total_accepted <= total_drafts"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_split_metric_prompt_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["heldout"]["metrics"]["b1"]["prompts"] = len(summary["splits"]["heldout"]["prompt_ids"]) + 1

    with pytest.raises(BenchError, match="objective metrics require heldout.b1.prompts to match splits.heldout.prompt_ids length"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_split_prompt_count_list_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["splits"]["heldout"]["prompts"] = len(summary["splits"]["heldout"]["prompt_ids"]) + 1

    with pytest.raises(BenchError, match="objective metrics require attached true_ar_baseline.splits.heldout.prompts to match splits.heldout.prompt_ids length"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_ratio_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["splits"]["full"]["metrics"]["b1"]["mtp_vs_true_ar_decode_ratio"] = 123.0

    with pytest.raises(BenchError, match="full.b1.mtp_vs_true_ar_decode_ratio to match attached true_ar_baseline"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_true_ar_split(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["true_ar_baseline"]["splits"]["heldout"]

    with pytest.raises(BenchError, match="objective metrics require attached true_ar_baseline.splits.heldout"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_true_ar_split_prompt_count_mismatch(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["splits"]["train"]["prompts"] = 5

    with pytest.raises(BenchError, match="attached true_ar_baseline.splits.train.prompts to match splits.train.prompt_ids length"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_positive_true_ar_split_tps(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["splits"]["full"]["decode_tok_s_weighted"] = 0.0

    with pytest.raises(BenchError, match="objective metrics require positive attached true_ar_baseline.splits.full.decode_tok_s_weighted"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_summary_repo_provenance(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["repo"]

    with pytest.raises(BenchError, match="objective summary requires repo provenance metadata"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_attached_true_ar_repo_provenance(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["true_ar_baseline"]["repo"]

    with pytest.raises(BenchError, match="attached true_ar_baseline requires repo provenance metadata"):
        objective_metrics_for_budget(summary, "b1")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda summary: summary["true_ar_baseline"]["repo"].__setitem__("repo_root", "/tmp/other-repo"),
            "objective metrics require attached true_ar_baseline.repo.repo_root to match summary repo_root",
        ),
        (
            lambda summary: summary["true_ar_baseline"]["repo"].__setitem__("git_commit", "other-commit"),
            "objective metrics require attached true_ar_baseline.repo.git_commit to match summary git_commit",
        ),
        (
            lambda summary: summary["repo"].__setitem__("git_commit", None),
            "objective metrics require summary and attached true_ar_baseline repo git_commit to be non-empty strings",
        ),
        (
            lambda summary: summary["true_ar_baseline"]["repo"].__setitem__("git_commit", None),
            "objective metrics require summary and attached true_ar_baseline repo git_commit to be non-empty strings",
        ),
    ],
)
def test_objective_metrics_for_budget_rejects_attached_true_ar_repo_mismatch(
    tmp_path: Path,
    mutate,
    message: str,
) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    mutate(summary)

    with pytest.raises(BenchError, match=message):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_attached_true_ar_protocol(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["true_ar_baseline"]["protocol"]
    summary["objectives"] = {}

    with pytest.raises(BenchError, match="attached true_ar_baseline requires true AR protocol metadata"):
        objective_metrics_for_budget(summary, "b1")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda summary: summary["true_ar_baseline"]["protocol"].__setitem__("model_normalized", "/tmp/wrong-model.gguf"),
            "attached true_ar_baseline protocol metadata model_normalized must match model",
        ),
        (
            lambda summary: summary["true_ar_baseline"]["protocol"].__setitem__("quant_normalized", "wrong-quant"),
            "attached true_ar_baseline protocol metadata quant_normalized must match quant",
        ),
        (
            lambda summary: summary["true_ar_baseline"]["protocol"].__setitem__("prompt_file_normalized", "/tmp/wrong-prompts.jsonl"),
            "attached true_ar_baseline protocol metadata prompt_file_normalized must match prompt_file",
        ),
        (
            lambda summary: summary.__setitem__("model", "/models/gguf/other.gguf"),
            "objective metrics require attached true_ar_baseline.protocol.model to match summary model",
        ),
        (
            lambda summary: summary.__setitem__("quant", "different quant"),
            "objective metrics require attached true_ar_baseline.protocol.quant to match summary quant",
        ),
        (
            lambda summary: summary.__setitem__("prompt_file", "benchmarks/prompts/other.jsonl"),
            "objective metrics require attached true_ar_baseline.protocol.prompt_file to match summary prompt_file",
        ),
        (
            lambda summary: summary["true_ar_baseline"]["protocol"].__setitem__("prompt_count", 9),
            "objective metrics require attached true_ar_baseline.protocol.prompt_count to match summary prompt count",
        ),
    ],
)
def test_objective_metrics_for_budget_rejects_attached_protocol_mismatch(
    tmp_path: Path,
    mutate,
    message: str,
) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    mutate(summary)
    summary["objectives"] = {}

    with pytest.raises(BenchError, match=message):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_non_string_summary_quant_even_if_protocol_matches(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["quant"] = 123
    summary["true_ar_baseline"]["protocol"]["quant"] = "123"
    summary["true_ar_baseline"]["protocol"]["quant_normalized"] = "123"
    summary["objectives"] = {}

    with pytest.raises(BenchError, match="objective metrics require summary quant to be a non-empty string"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_summary_command_provenance(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["commands"] = []
    summary["objectives"] = {}

    with pytest.raises(BenchError, match="objective summary requires non-empty commands provenance"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_missing_attached_true_ar_command_provenance(tmp_path: Path) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    del summary["true_ar_baseline"]["commands"]
    summary["objectives"] = {}

    with pytest.raises(BenchError, match="attached true_ar_baseline requires non-empty commands provenance"):
        objective_metrics_for_budget(summary, "b1")


@pytest.mark.parametrize("source", [None, "", 123])
def test_objective_metrics_for_budget_rejects_missing_attached_true_ar_source_provenance(tmp_path: Path, source: object) -> None:
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary["true_ar_baseline"]["source"] = source
    summary["objectives"] = {}

    with pytest.raises(BenchError, match="attached true_ar_baseline requires non-empty source provenance"):
        objective_metrics_for_budget(summary, "b1")


def test_objective_metrics_for_budget_rejects_partial_suite_even_with_present_category_heldouts(tmp_path: Path) -> None:
    baseline_path = tmp_path / "partial-true-ar.json"
    prompts = [
        {"id": "code_merge_intervals", "category": "code", "prompt": "write code"},
        {"id": "code_markdown_table", "category": "code", "prompt": "write table"},
        {"id": "general_en_plan", "category": "general_en", "prompt": "plan"},
        {"id": "general_en_explain", "category": "general_en", "prompt": "explain"},
    ]
    _write_true_ar_baseline(
        baseline_path,
        [
            {"id": "code_merge_intervals", "category": "code", "output_tokens": 10, "decode_ms": 100.0},
            {"id": "code_markdown_table", "category": "code", "output_tokens": 10, "decode_ms": 100.0},
            {"id": "general_en_plan", "category": "general_en", "output_tokens": 10, "decode_ms": 100.0},
            {"id": "general_en_explain", "category": "general_en", "output_tokens": 10, "decode_ms": 100.0},
        ],
        prompt_text_by_id={row["id"]: row["prompt"] for row in prompts},
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    raw = {
        1: [
            _row(row["id"], row["category"], output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)
            for row in prompts
        ]
    }
    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=list(TEST_SUMMARY_COMMANDS))

    assert summary["splits"]["contract"]["heldout_has_all_present_categories"] is True
    assert summary["splits"]["contract"]["full_suite_matches_default"] is False
    assert summary["objective_metrics_available"] is False
    assert "full default" in summary["objective_metrics_blocker"]
    with pytest.raises(BenchError, match="full default"):
        objective_metrics_for_budget(summary, "b1")


def test_compare_objective_metrics_passes_when_full_and_heldout_do_not_regress(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=20.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0)

    comparison = compare_objective_metrics(baseline, candidate, "b1")

    assert comparison["passed"] is True
    assert comparison["guarded_improved"] is True
    assert comparison["decision_state"] == "pass_speed_improved"
    assert comparison["nonregression_fields"] == ["decode_tok_s_weighted", "mtp_vs_true_ar_decode_ratio"]
    assert comparison["required_speed_improvement_fields"] == ["decode_tok_s_weighted", "mtp_vs_true_ar_decode_ratio"]
    assert comparison["report_only_fields"] == ["accepted_per_output", "draft_acceptance"]
    assert comparison["guarded_split_scopes"] == ["full", "heldout"]
    assert comparison["guarded_category_scopes"] == ["code", "general_en", "general_ja", "mixed_ja_en"]
    assert comparison["train_report_only"] is True
    assert comparison["regressions"] == []
    assert comparison["missing_required_speed_improvements"] == []
    assert any(improvement.get("split") == "heldout" for improvement in comparison["improvements"])
    assert any(improvement.get("category") == "code" for improvement in comparison["improvements"])
    assert comparison["deltas"]["full"]["accepted_per_output"] > 0
    assert comparison["deltas"]["heldout"]["accepted_per_output"] > 0
    assert comparison["deltas"]["full"]["mtp_vs_true_ar_decode_ratio"] > 0
    assert comparison["category_deltas"]["code"]["accepted_per_output"] > 0
    assert "accepted_per_output is report-only" in comparison["decision_rule"]
    assert "train deltas are report-only" in comparison["decision_rule"]


def test_compare_objective_metrics_does_not_count_accepted_output_only_as_guarded_improvement(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0)

    comparison = compare_objective_metrics(baseline, candidate, "b1")

    assert comparison["passed"] is True
    assert comparison["guarded_improved"] is False
    assert comparison["decision_state"] == "pass_no_speed_improvement"
    assert comparison["deltas"]["full"]["accepted_per_output"] > 0
    assert comparison["report_only_improvements"]
    assert comparison["improvements"] == []
    assert {item["field"] for item in comparison["missing_required_speed_improvements"]} == {
        "decode_tok_s_weighted",
        "mtp_vs_true_ar_decode_ratio",
    }


def test_compare_objective_metrics_rejects_changed_true_ar_baseline(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0, true_ar_name="baseline-ar")
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0, true_ar_name="candidate-ar")

    with pytest.raises(BenchError, match="identical attached true_ar_baseline"):
        compare_objective_metrics(baseline, candidate, "b1")


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf")])
def test_compare_objective_metrics_rejects_invalid_tolerance(tmp_path: Path, tolerance: float) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[0] * 10, draft_ms=10.0)

    with pytest.raises(BenchError, match="objective comparison tolerance must be finite and non-negative"):
        compare_objective_metrics(baseline, candidate, "b1", tolerance=tolerance)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda summary: summary.update({"cycles": 2}),
    ],
)
def test_compare_objective_metrics_rejects_changed_protocol_metadata(tmp_path: Path, mutate) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = copy.deepcopy(baseline)
    mutate(candidate)

    with pytest.raises(BenchError, match="identical benchmark protocol metadata"):
        compare_objective_metrics(baseline, candidate, "b1")


def test_compare_objective_metrics_reports_heldout_draft_acceptance_regression(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2, 2, 2, 0, 2, 0, 2, 0, 2, 0], draft_ms=10.0)

    comparison = compare_objective_metrics(baseline, candidate, "b1")

    assert comparison['passed'] and not comparison['guarded_improved']
    assert not compare_objective_metrics(baseline, candidate, 'b1', guard_acceptance=True)['passed']
    assert {
        "split": "heldout",
        "field": "draft_acceptance",
        "baseline": comparison["baseline"]["heldout"]["draft_acceptance"],
        "candidate": comparison["candidate"]["heldout"]["draft_acceptance"],
        "delta": comparison["deltas"]["heldout"]["draft_acceptance"],
    } in comparison['report_only_regressions']
    assert comparison["deltas"]["train"]["accepted_per_output"] > 0


def test_compare_objective_metrics_rejects_true_ar_ratio_regression(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[1] * 10, draft_ms=200.0)

    comparison = compare_objective_metrics(baseline, candidate, "b1")

    assert comparison["passed"] is False
    assert any(
        regression["field"] == "mtp_vs_true_ar_decode_ratio" and regression["split"] in {"full", "heldout"}
        for regression in comparison["regressions"]
    )


def test_compare_objective_metrics_faster_despite_category_draft_regression(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=20.0, drafts=[2] * 10)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[0, 0, 0, 0, 2, 2, 2, 2, 2, 2], draft_ms=10.0)

    comparison = compare_objective_metrics(baseline, candidate, "b1")

    assert comparison["deltas"]["full"]["draft_acceptance"] > 0
    assert comparison["deltas"]["heldout"]["draft_acceptance"] > 0
    assert comparison["category_deltas"]["code"]["draft_acceptance"] < 0
    assert comparison['passed'] and comparison['guarded_improved']
    assert {
        "category": "code",
        "field": "draft_acceptance",
        "baseline": comparison["baseline"]["category_metrics"]["code"]["draft_acceptance"],
        "candidate": comparison["candidate"]["category_metrics"]["code"]["draft_acceptance"],
        "delta": comparison["category_deltas"]["code"]["draft_acceptance"],
    } in comparison['report_only_regressions']


def test_comparison_uses_metric_specific_noise(tmp_path):
    baseline = _default_objective_summary(tmp_path, 'base', accepted=[1]*10, draft_ms=10., budgets=(1, 2))
    candidate = _default_objective_summary(tmp_path, 'cand', accepted=[1]*10, draft_ms=11., budgets=(1, 2))
    compare = compare_objective_metrics_for_budgets
    # The fixture loses 0.82 tok/s at B1 and 1.37 tok/s at B2.
    report = compare(baseline, candidate, [1, 2], tok_s_tolerance=1.)
    assert {r['budget'] for r in report['regressions'] if r['field'] == 'decode_tok_s_weighted'} == {'b2'}
    report = compare(baseline, candidate, [1, 2], tok_s_tolerance=1.5)
    assert {r['field'] for r in report['regressions']} == {'mtp_vs_true_ar_decode_ratio'}
    assert compare(baseline, candidate, [1, 2], tok_s_tolerance=1.5, ratio_tolerance=.02)['passed']
    for field in ('tok_s_tolerance', 'ratio_tolerance', 'acceptance_tolerance'):
        with pytest.raises(BenchError, match='tolerance'):
            compare(baseline, candidate, [1, 2], **{field: float('nan')})


def test_compare_objective_metrics_for_budgets_tracks_b1_primary_and_b2_b3_guards(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=20.0, budgets=(1, 2, 3))
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0, budgets=(1, 2, 3))

    comparison = compare_objective_metrics_for_budgets(baseline, candidate, [1, 2, 3])

    assert comparison["budgets"] == ["b1", "b2", "b3"]
    assert comparison["primary_budget"] == "b1"
    assert comparison["passed"] is True
    assert comparison["guarded_improved"] is True
    assert comparison["all_guarded_improved"] is True
    assert comparison["per_budget"]["b2"]["passed"] is True
    assert comparison["per_budget"]["b3"]["passed"] is True
    assert "every listed budget" in comparison["decision_rule"]


def test_compare_objective_metrics_for_budgets_fails_when_b2_regresses(tmp_path: Path) -> None:
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0, budgets=(1, 2, 3))
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=20.0, budgets=(1, 2, 3))

    comparison = compare_objective_metrics_for_budgets(baseline, candidate, [1, 2, 3])

    assert comparison["passed"] is False
    assert comparison["guarded_improved"] is False
    assert comparison["decision_state"] == "fail_regressed"
    assert any(item["budget"] == "b2" for item in comparison["regressions"])


def test_objective_metrics_cli_prints_guarded_metrics(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    metrics = json.loads(completed.stdout)
    assert metrics["budget"] == "b1"
    assert metrics["full"]["accepted_per_output"] == pytest.approx(55 / 100)
    assert metrics["heldout"]["prompts"] == 4
    assert metrics["speed_claim_eligible"] is False


def test_objective_metrics_cli_can_print_scalar_metric(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
            "--objective-split",
            "heldout",
            "--objective-field",
            "accepted_per_output",
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    assert float(completed.stdout.strip()) == pytest.approx(28 / 40)


def test_objective_metrics_cli_can_write_output_artifact_with_scalar_stdout(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    output_path = tmp_path / "objective" / "metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
            "--objective-split",
            "heldout",
            "--objective-field",
            "accepted_per_output",
            "--objective-output-json",
            str(output_path),
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    assert float(completed.stdout.strip()) == pytest.approx(28 / 40)
    assert output_path.exists()
    metrics = json.loads(output_path.read_text(encoding="utf-8"))
    assert metrics["budget"] == "b1"
    assert metrics["heldout"]["accepted_per_output"] == pytest.approx(28 / 40)
    assert metrics["category_metrics"]["code"]["accepted_per_output"] == pytest.approx(10 / 40)
    assert metrics["objective_sources"] == {
        "summary_json": str(summary_path),
        "summary_json_resolved": str(summary_path.resolve(strict=False)),
    }
    assert metrics["objective_cwd"] == str(repo_root)
    assert "--objective-summary-json" in metrics["objective_command"]
    assert str(summary_path) in metrics["objective_command"]
    assert "--objective-output-json" in metrics["objective_command"]
    assert str(output_path) in metrics["objective_command"]
    assert metrics["objective_output_json"] == str(output_path)
    assert metrics["objective_output_json_resolved"] == str(output_path.resolve(strict=False))


def test_objective_metrics_cli_rejects_output_over_input(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
            "--objective-output-json",
            str(summary_path),
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode != 0
    assert "--objective-output-json must not overwrite the summary JSON input" in completed.stderr


def test_objective_metrics_cli_can_print_category_scalar_metric(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
            "--objective-category",
            "code",
            "--objective-field",
            "accepted_per_output",
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    assert float(completed.stdout.strip()) == pytest.approx(10 / 40)


def test_objective_metrics_cli_requires_scalar_split_and_field_together(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
            "--objective-split",
            "full",
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode != 0
    assert "--objective-split and --objective-field must be provided together" in completed.stderr


def test_objective_metrics_cli_requires_scalar_category_and_field_together(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
            "--objective-category",
            "code",
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode != 0
    assert "--objective-category and --objective-field must be provided together" in completed.stderr


def test_objective_metrics_cli_rejects_split_and_category_together(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = _default_objective_summary(tmp_path, "summary", accepted=[1] * 10, draft_ms=10.0)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
            "--objective-split",
            "full",
            "--objective-category",
            "code",
            "--objective-field",
            "accepted_per_output",
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode != 0
    assert "--objective-split and --objective-category are mutually exclusive" in completed.stderr


def test_compare_objective_metrics_cli_prints_comparison(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=20.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0)
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    output_path = tmp_path / "comparisons" / "decision.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--compare-baseline-summary-json",
            str(baseline_path),
            "--compare-candidate-summary-json",
            str(candidate_path),
            "--compare-budget",
            "b1",
            "--compare-output-json",
            str(output_path),
            "--compare-require-pass",
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    comparison = json.loads(completed.stdout)
    assert output_path.exists()
    assert json.loads(output_path.read_text(encoding="utf-8")) == comparison
    assert comparison["passed"] is True
    assert comparison["regressions"] == []
    assert comparison["deltas"]["full"]["accepted_per_output"] > 0
    assert comparison["comparison_sources"] == {
        "baseline_summary_json": str(baseline_path),
        "baseline_summary_json_resolved": str(baseline_path.resolve(strict=False)),
        "candidate_summary_json": str(candidate_path),
        "candidate_summary_json_resolved": str(candidate_path.resolve(strict=False)),
    }
    assert comparison["comparison_cwd"] == str(repo_root)
    assert "--compare-baseline-summary-json" in comparison["comparison_command"]
    assert str(baseline_path) in comparison["comparison_command"]
    assert "--compare-candidate-summary-json" in comparison["comparison_command"]
    assert str(candidate_path) in comparison["comparison_command"]
    assert "--compare-output-json" in comparison["comparison_command"]
    assert str(output_path) in comparison["comparison_command"]
    assert comparison["comparison_output_json"] == str(output_path)
    assert comparison["comparison_output_json_resolved"] == str(output_path.resolve(strict=False))


def test_compare_objective_metrics_cli_prints_b1_b2_b3_comparison(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=20.0, budgets=(1, 2, 3))
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0, budgets=(1, 2, 3))
    baseline_path = tmp_path / "baseline-b123.json"
    candidate_path = tmp_path / "candidate-b123.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--compare-baseline-summary-json",
            str(baseline_path),
            "--compare-candidate-summary-json",
            str(candidate_path),
            "--compare-budgets",
            "1,2,3",
            "--compare-require-pass",
            "--compare-require-guarded-improvement",
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    comparison = json.loads(completed.stdout)
    assert comparison["budgets"] == ["b1", "b2", "b3"]
    assert comparison["primary_budget"] == "b1"
    assert comparison["passed"] is True
    assert comparison["guarded_improved"] is True
    assert comparison["per_budget"]["b2"]["passed"] is True
    assert comparison["per_budget"]["b3"]["passed"] is True
    assert "--compare-budgets" in comparison["comparison_command"]


def test_compare_objective_metrics_cli_rejects_output_over_input(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=20.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0)
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--compare-baseline-summary-json",
            str(baseline_path),
            "--compare-candidate-summary-json",
            str(candidate_path),
            "--compare-budget",
            "b1",
            "--compare-output-json",
            str(baseline_path),
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode != 0
    assert "--compare-output-json must not overwrite compared summary JSON inputs" in completed.stderr


def test_compare_objective_metrics_cli_can_require_guarded_improvement(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = copy.deepcopy(baseline)
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--compare-baseline-summary-json",
            str(baseline_path),
            "--compare-candidate-summary-json",
            str(candidate_path),
            "--compare-budget",
            "b1",
            "--compare-require-pass",
            "--compare-require-guarded-improvement",
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 2
    comparison = json.loads(completed.stdout)
    assert comparison["passed"] is True
    assert comparison["guarded_improved"] is False
    assert comparison["decision_state"] == "pass_no_speed_improvement"
    assert comparison["regressions"] == []
    assert comparison["improvements"] == []


def test_compare_objective_metrics_cli_can_require_draft_acceptance_improvement(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=20.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2] * 10, draft_ms=10.0)
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--compare-baseline-summary-json",
            str(baseline_path),
            "--compare-candidate-summary-json",
            str(candidate_path),
            "--compare-budget",
            "b1",
            "--compare-require-pass",
            "--compare-require-guarded-improvement",
            "--compare-require-draft-acceptance-improvement",
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 2
    comparison = json.loads(completed.stdout)
    assert comparison["passed"] is True
    assert comparison["guarded_improved"] is True
    assert comparison["draft_acceptance_improved"] is False
    assert comparison["decision_state"] == "pass_speed_improved"


def test_compare_objective_metrics_cli_can_fail_on_regression(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[2, 2, 2, 0, 2, 0, 2, 0, 2, 0], draft_ms=10.0)
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--compare-baseline-summary-json",
            str(baseline_path),
            "--compare-candidate-summary-json",
            str(candidate_path),
            "--compare-budget",
            "b1",
            "--compare-require-pass", "--compare-guard-acceptance",
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 2
    comparison = json.loads(completed.stdout)
    assert comparison["passed"] is False
    assert comparison["decision_state"] == "fail_regressed"
    assert any(regression["split"] == "heldout" for regression in comparison["regressions"])


def test_compare_objective_metrics_cli_honors_explicit_tolerance(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    baseline = _default_objective_summary(tmp_path, "baseline", accepted=[1] * 10, draft_ms=10.0)
    candidate = _default_objective_summary(tmp_path, "candidate", accepted=[1] * 10, draft_ms=11.0)
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--compare-baseline-summary-json",
            str(baseline_path),
            "--compare-candidate-summary-json",
            str(candidate_path),
            "--compare-budget",
            "b1",
            "--compare-require-pass",
            "--compare-tolerance",
            "1.0",
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    comparison = json.loads(completed.stdout)
    assert comparison["passed"] is True
    assert comparison["tolerance"] == 1.0
    assert comparison["deltas"]["full"]["mtp_vs_true_ar_decode_ratio"] < 0.0
    assert comparison["regressions"] == []


def test_objective_metrics_cli_rejects_verifier_only_summary(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}
    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=[])
    summary_path = tmp_path / "verifier-only-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_mtp_category_bench.py"),
            "--objective-summary-json",
            str(summary_path),
            "--objective-budget",
            "b1",
        ],
        cwd=repo_root,
        text=True,
        capture_output=True,
    )

    assert completed.returncode != 0
    assert "true_ar_comparison_available=true" in completed.stderr


def test_objective_metrics_for_budget_rejects_verifier_only_summary() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}
    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=[])

    assert summary["objective_metrics_available"] is False
    assert summary["objective_metrics_blocker"] == "true AR comparison is not attached"
    assert summary["objectives"] == {}
    with pytest.raises(BenchError, match="true_ar_comparison_available=true"):
        objective_metrics_for_budget(summary, "b1")


@pytest.mark.parametrize(
    ("row_patch", "message"),
    [
        ({"decode_ms": float("nan")}, "non-finite timing"),
        ({"output_tokens": 0}, "positive output_tokens"),
        ({"output_tokens": "10"}, "positive output_tokens"),
        ({"warmup_decode_tokens": True}, "warmup_decode_tokens must match artifact warmup_decode_tokens"),
    ],
)
def test_category_summary_rejects_invalid_true_ar_prompt_metrics(tmp_path: Path, row_patch: dict, message: str) -> None:
    baseline_path = tmp_path / "true-ar.json"
    row = {"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}
    row.update(row_patch)
    _write_true_ar_baseline(baseline_path, [row], prompt_text_by_id={"code_1": "write code"})
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_decode_token_mismatch(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 9, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="output_tokens must match artifact decode_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_row_warmup_tokens(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        include_row_warmup_tokens=False,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="warmup_decode_tokens must match artifact warmup_decode_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_row_warmup_token_mismatch(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0, "warmup_decode_tokens": 2}],
        prompt_text_by_id={"code_1": "write code"},
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="warmup_decode_tokens must match artifact warmup_decode_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_finite_logits_evidence(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        include_finite_logits=False,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="requires finite_final_logits=true"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_with_nonfinite_final_logits(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0, "finite_final_logits": False}],
        prompt_text_by_id={"code_1": "write code"},
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="requires finite_final_logits=true"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_schema(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        schema=None,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR baseline artifact requires schema=1"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_dry_run_status(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        status="dry_run",
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR baseline artifact requires status='complete'"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_wrong_kind(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        kind="legacy_true_ar",
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR baseline artifact requires kind='hipengine_gguf_true_ar_category_baseline'"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_quant(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        quant=None,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match=r"protocol metadata missing fields: \['quant'\]"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_quant_mismatch(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        quant="UD-Q8_0 GGUF",
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR quant mismatch"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_model_mismatch(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        model="/models/gguf/other-model.gguf",
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR model path mismatch"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_prompt_file_mismatch(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        prompt_file="benchmarks/prompts/other.jsonl",
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR prompt_file mismatch"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_prompt_count_mismatch(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        prompt_count=2,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR prompt_count mismatch"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_decode_tokens(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        decode_tokens=None,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match=r"protocol metadata missing fields: \['decode_tokens'\]"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_boolean_schema(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        schema=True,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR baseline artifact requires schema=1"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_boolean_decode_tokens(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        decode_tokens=True,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR baseline artifact protocol metadata requires positive decode_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_invalid_warmup_decode_tokens(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        warmup_decode_tokens=-1,
    )
    args = SimpleNamespace(
        model=TEST_MODEL,
        prompts=TEST_PROMPTS,
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="requires non-negative warmup_decode_tokens"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_command_provenance(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        include_commands=False,
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR baseline artifact requires non-empty commands provenance"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_repo_provenance(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        include_repo=False,
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR baseline artifact requires repo provenance metadata"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_prompt_hash_mismatch(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0, "prompt_sha256": "0" * 64}],
        prompt_text_by_id={"code_1": "write code"},
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="true AR prompt hash mismatch"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_prompt_hashes(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        include_prompt_hashes=False,
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="requires prompt_hashes metadata"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_row_prompt_hash(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
        include_row_hashes=False,
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match="requires prompt_sha256"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda payload: payload["prompt_hashes"].__setitem__("code_1", 123),
            "true AR prompt_hashes.code_1 requires 64-character SHA-256 hex",
        ),
        (
            lambda payload: payload["prompt_hashes"].__setitem__("   ", payload["prompt_hashes"].pop("code_1")),
            "true AR prompt_hashes keys must be non-empty strings",
        ),
        (
            lambda payload: payload["prompt_metrics"][0].__setitem__("id", 123),
            r"true AR prompt_metrics\[0\]\.id must be a non-empty string",
        ),
        (
            lambda payload: payload["prompt_metrics"][0].__setitem__("id", "   "),
            r"true AR prompt_metrics\[0\]\.id must be a non-empty string",
        ),
        (
            lambda payload: payload["prompt_metrics"][0].__setitem__("category", 123),
            "true AR prompt_metrics row category for code_1 must be a non-empty string",
        ),
        (
            lambda payload: payload["prompt_metrics"][0].__setitem__("category", "   "),
            "true AR prompt_metrics row category for code_1 must be a non-empty string",
        ),
        (
            lambda payload: payload["prompt_metrics"][0].__setitem__("prompt_sha256", 123),
            "true AR prompt_metrics row code_1 requires 64-character SHA-256 hex",
        ),
    ],
)
def test_category_summary_rejects_true_ar_prompt_provenance_coercion(
    tmp_path: Path,
    mutate: object,
    message: str,
) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
    )
    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    mutate(payload)
    baseline_path.write_text(json.dumps(payload), encoding="utf-8")
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}

    with pytest.raises(BenchError, match=message):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_without_same_prompt_suite_flag(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [
            {"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0},
            {"id": "general_1", "category": "general_en", "output_tokens": 20, "decode_ms": 200.0},
        ],
        prompt_text_by_id={"code_1": "write code", "general_1": "explain"},
        same_prompt_suite=None,
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "general_1", "category": "general_en", "prompt": "explain"},
    ]
    raw = {
        1: [
            _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
            _row("general_1", "general_en", output=20, accepted=2, drafts=2, ar_ms=200.0, draft_ms=20.0),
        ]
    }

    with pytest.raises(BenchError, match="same_prompt_suite=true"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_category_summary_rejects_true_ar_baseline_with_missing_prompt(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [
            {"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0},
        ],
        prompt_text_by_id={"code_1": "write code", "general_1": "explain"},
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "general_1", "category": "general_en", "prompt": "explain"},
    ]
    raw = {
        1: [
            _row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0),
            _row("general_1", "general_en", output=20, accepted=2, drafts=2, ar_ms=200.0, draft_ms=20.0),
        ]
    }

    with pytest.raises(BenchError, match="must exactly match selected prompts"):
        build_summary(args=args, prompts=prompts, raw=raw, commands=[])


def test_true_ar_category_artifact_schema_matches_attachment_contract() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        decode_tokens=32,
        warmup_decode_tokens=1,
    )
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "general_1", "category": "general_en", "prompt": "explain"},
    ]
    prompt_metrics = [
        {"id": "code_1", "category": "code", "output_tokens": 32, "decode_ms": 640.0, "warmup_decode_tokens": 1, "finite_final_logits": True},
        {"id": "general_1", "category": "general_en", "output_tokens": 32, "decode_ms": 320.0, "warmup_decode_tokens": 1, "finite_final_logits": True},
    ]

    artifact = build_true_ar_artifact(args=args, prompts=prompts, prompt_metrics=prompt_metrics, commands=["cmd"])

    assert artifact["kind"] == "hipengine_gguf_true_ar_category_baseline"
    assert artifact["repo"]["repo_root"]
    assert set(artifact["repo"]) == {"repo_root", "git_commit", "git_branch", "git_tracked_dirty", "git_untracked_count"}
    provenance = validate_artifact_provenance(artifact["provenance"])
    assert provenance["model_path"] == str(Path(args.model).resolve())
    assert provenance["quant"] == "gguf_q4_k_m"
    assert provenance["timing_protocol"] == "eager_decode_loop"
    assert artifact["performance_claim"] is False
    assert artifact["true_autoregressive_path"] is True
    assert artifact["same_timing_protocol"] is True
    assert artifact["same_prompt_suite"] is True
    assert artifact["timing_protocol"]["decode_path"] == "eager_step"
    assert artifact["timing_protocol"]["graph_steps_per_replay"] == 0
    assert artifact["timing_protocol"]["decode_repack"] is False
    assert artifact["timing_protocol"]["use_gemv_decode"] is False
    assert artifact["prompt_ids"] == ["code_1", "general_1"]
    assert artifact["prompt_hashes"] == {"code_1": prompt_sha256("write code"), "general_1": prompt_sha256("explain")}
    assert artifact["prompt_metrics"][0]["prompt_sha256"] == prompt_sha256("write code")
    assert artifact["prompt_metrics"][0]["warmup_decode_tokens"] == 1
    assert artifact["prompt_metrics"][0]["finite_final_logits"] is True
    assert artifact["prompt_metrics"][1]["prompt_sha256"] == prompt_sha256("explain")
    assert artifact["totals"]["decode_tok_s_weighted"] == pytest.approx(64 / 0.960)
    assert artifact["categories"]["code"]["decode_tok_s_weighted"] == pytest.approx(50.0)
    assert artifact["categories"]["general_en"]["decode_tok_s_weighted"] == pytest.approx(100.0)
    assert artifact["prompt_metrics"] is prompt_metrics


def test_true_ar_category_artifact_rejects_prompt_order_mismatch() -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        decode_tokens=32,
        warmup_decode_tokens=1,
    )
    prompts = [
        {"id": "code_1", "category": "code", "prompt": "write code"},
        {"id": "general_1", "category": "general_en", "prompt": "explain"},
    ]
    prompt_metrics = [
        {"id": "general_1", "category": "general_en", "output_tokens": 32, "decode_ms": 320.0},
        {"id": "code_1", "category": "code", "output_tokens": 32, "decode_ms": 640.0},
    ]

    with pytest.raises(BenchError, match="order/ids must match"):
        build_true_ar_artifact(args=args, prompts=prompts, prompt_metrics=prompt_metrics, commands=[])


def test_markdown_labels_verifier_off_as_diagnostic_not_plain_ar(tmp_path: Path) -> None:
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}
    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=[])

    markdown_path = tmp_path / "summary.md"
    write_markdown(summary, markdown_path)
    markdown = markdown_path.read_text(encoding="utf-8")

    assert "Diagnostic only" in markdown
    assert "vs verifier off" in markdown
    assert "vs true AR" not in markdown
    assert "| vs AR |" not in markdown


def test_markdown_separates_true_ar_from_verifier_off(tmp_path: Path) -> None:
    baseline_path = tmp_path / "true-ar.json"
    _write_true_ar_baseline(
        baseline_path,
        [{"id": "code_1", "category": "code", "output_tokens": 10, "decode_ms": 100.0}],
        prompt_text_by_id={"code_1": "write code"},
    )
    args = SimpleNamespace(
        model="/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        prompts="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
        cycles=1,
        raw_root="/tmp/raw",
        true_ar_baseline_json=baseline_path,
    )
    prompts = [{"id": "code_1", "category": "code", "prompt": "write code"}]
    raw = {1: [_row("code_1", "code", output=10, accepted=1, drafts=1, ar_ms=100.0, draft_ms=10.0)]}
    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=[])

    markdown_path = tmp_path / "summary.md"
    write_markdown(summary, markdown_path)
    markdown = markdown_path.read_text(encoding="utf-8")

    assert "true no-MTP AR baseline attached" in markdown
    assert "not a retained speed claim" in markdown
    assert "vs verifier off | vs true AR" in markdown
    assert "| vs AR |" not in markdown


def test_true_ar_category_cli_dry_run_emits_attachable_schema(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"dry-run-placeholder")
    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text(
        json.dumps({"id": "code_1", "category": "code", "prompt": "write code"}) + "\n"
        + json.dumps({"id": "general_1", "category": "general_en", "prompt": "explain"}) + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "true-ar-baseline.json"
    raw_root = tmp_path / "raw"

    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "gguf_true_ar_category_bench.py"),
            "--model",
            str(model_path),
            "--prompts",
            str(prompts_path),
            "--decode-tokens",
            "4",
            "--raw-root",
            str(raw_root),
            "--output",
            str(output_path),
            "--dry-run",
        ],
        cwd=repo_root,
        check=True,
        text=True,
        capture_output=True,
    )

    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    assert artifact["kind"] == "hipengine_gguf_true_ar_category_baseline"
    assert artifact["status"] == "dry_run"
    assert artifact["performance_claim"] is False
    assert artifact["true_autoregressive_path"] is True
    assert artifact["same_timing_protocol"] is True
    assert artifact["same_prompt_suite"] is True
    assert artifact["timing_protocol"]["decode_path"] == "eager_step"
    assert artifact["timing_protocol"]["decode_repack"] is True
    assert artifact["timing_protocol"]["use_gemv_decode"] is True
    assert artifact["prompt_ids"] == ["code_1", "general_1"]
    assert artifact["prompt_hashes"] == {"code_1": prompt_sha256("write code"), "general_1": prompt_sha256("explain")}
    assert [row["id"] for row in artifact["prompt_metrics"]] == ["code_1", "general_1"]
    assert all(row["output_tokens"] == 4 for row in artifact["prompt_metrics"])
    assert artifact["totals"]["total_output_tokens"] == 8
