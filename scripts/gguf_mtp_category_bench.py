#!/usr/bin/env python3
"""Run hipEngine native GGUF-MTP diagnostics over the category prompt suite.

This is a thin wrapper around ``scripts/gguf_mtp_bench.py``.  It deliberately
uses the existing native GGUF MTP diagnostic path and aggregates its per-prompt
JSON outputs into llama.cpp-style total/category tables for off/B1..B5.

Important: ``off`` is the target-AR verifier timing measured inside the B1
diagnostic run (sum visible output tokens / sum target AR verify time), not an
independent no-MTP autoregressive generation path.  Therefore this wrapper is
acceptance/economics diagnostic evidence only: its speed ratios are not eligible
as retained "MTP beats AR" claims until the benchmark script measures a true AR
baseline under the same prompt suite and timing protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hipengine.benchmark.provenance import collect_artifact_provenance

DEFAULT_MODEL = Path("/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
DEFAULT_PROMPTS = REPO_ROOT / "benchmarks" / "prompts" / "mtpbench-code-general-ja.jsonl"
DEFAULT_BUDGETS = "1,2,3,4,5"
DEFAULT_FULL_PROMPT_IDS = (
    "code_merge_intervals",
    "code_topological_sort",
    "code_lru_cache",
    "code_markdown_table",
    "general_en_plan",
    "general_en_explain",
    "general_ja_plan",
    "general_ja_explain",
    "mixed_ja_en_translate",
    "mixed_ja_en_review",
)
DEFAULT_HELDOUT_PROMPT_IDS = frozenset(
    {
        "code_markdown_table",
        "general_en_explain",
        "general_ja_explain",
        "mixed_ja_en_review",
    }
)
REPO_PROVENANCE_FIELDS = ("repo_root", "git_commit", "git_branch", "git_tracked_dirty", "git_untracked_count")
MTP_CATEGORY_SCHEMA = 1
MTP_CATEGORY_KIND = "hipengine_gguf_mtp_category_matrix"
TRUE_AR_SCHEMA = 1
TRUE_AR_KIND = "hipengine_gguf_true_ar_category_baseline"
TRUE_AR_PROTOCOL_FIELDS = ("model", "quant", "prompt_file", "prompt_count", "decode_tokens", "warmup_decode_tokens")
TRUE_AR_PRODUCTION_TIMING_REQUIRED = {
    "decode_repack": True,
    "effective_decode_repack": True,
    "use_gemv_decode": True,
    "effective_use_gemv_decode": True,
    "use_wmma_prefill": True,
    "effective_use_wmma_prefill": True,
}
PROMPT_MESSAGE_ROLES = frozenset({"system", "user", "assistant"})


class BenchError(RuntimeError):
    pass


def parse_budgets(text: str) -> list[int]:
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(part == "" for part in parts):
        raise BenchError("--budgets entries must be non-empty integers")
    try:
        budgets = [int(part) for part in parts]
    except ValueError as exc:
        raise BenchError("--budgets entries must be integers") from exc
    bad = [b for b in budgets if b < 1 or b > 8]
    if bad:
        raise BenchError(f"budgets must be in 1..8 for gguf_mtp_bench.py: {bad}")
    duplicates = sorted({budget for budget in budgets if budgets.count(budget) > 1})
    if duplicates:
        raise BenchError(f"--budgets must not contain duplicates: {duplicates}")
    return budgets


def load_prompt_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise BenchError(f"{path}:{line_no}: prompt row must be an object")
            raw_id = raw.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise BenchError(f"{path}:{line_no}: prompt id must be a non-empty string")
            prompt_id = raw_id
            if prompt_id in seen_ids:
                raise BenchError(f"{path}:{line_no}: duplicate prompt id: {prompt_id}")
            seen_ids.add(prompt_id)
            raw_category = raw.get("category")
            if not isinstance(raw_category, str) or not raw_category.strip():
                raise BenchError(f"{path}:{line_no}: category must be a non-empty string")
            category = raw_category
            has_prompt = "prompt" in raw
            has_messages = "messages" in raw
            if has_prompt and has_messages:
                raise BenchError(f"{path}:{line_no}: expected exactly one of prompt or messages[]")
            if has_prompt:
                prompt_text = raw["prompt"]
                if not isinstance(prompt_text, str):
                    raise BenchError(f"{path}:{line_no}: prompt text must be a string")
            else:
                messages = raw.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise BenchError(f"{path}:{line_no}: expected prompt or messages[]")
                user_parts: list[str] = []
                for msg_index, msg in enumerate(messages):
                    if not isinstance(msg, dict):
                        raise BenchError(f"{path}:{line_no}: messages[{msg_index}] must be an object")
                    role = msg.get("role")
                    if not isinstance(role, str) or not role:
                        raise BenchError(f"{path}:{line_no}: messages[{msg_index}].role must be a non-empty string")
                    if role not in PROMPT_MESSAGE_ROLES:
                        raise BenchError(f"{path}:{line_no}: messages[{msg_index}].role must be one of {sorted(PROMPT_MESSAGE_ROLES)}")
                    content = msg.get("content")
                    if not isinstance(content, str):
                        raise BenchError(f"{path}:{line_no}: messages[{msg_index}].content must be a string")
                    if role == "user" and content:
                        user_parts.append(content)
                prompt_text = "\n\n".join(user_parts)
            if not prompt_text or not prompt_text.strip():
                raise BenchError(f"{path}:{line_no}: prompt text is empty")
            rows.append({"id": prompt_id, "category": category, "prompt": prompt_text, "source": raw})
    if not rows:
        raise BenchError(f"{path} contained no prompt rows")
    return rows


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def git_output(args: list[str]) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def repo_provenance() -> dict[str, Any]:
    tracked_dirty = None
    diff = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--quiet"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    staged = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--cached", "--quiet"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if diff.returncode in {0, 1} and staged.returncode in {0, 1}:
        tracked_dirty = diff.returncode == 1 or staged.returncode == 1
    untracked = git_output(["ls-files", "--others", "--exclude-standard"])
    untracked_count = None if untracked is None else len([line for line in untracked.splitlines() if line.strip()])
    return {
        "repo_root": str(REPO_ROOT),
        "git_commit": git_output(["rev-parse", "HEAD"]),
        "git_branch": git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_tracked_dirty": tracked_dirty,
        "git_untracked_count": untracked_count,
    }


def artifact_provenance(args: argparse.Namespace) -> dict[str, Any]:
    """Return the canonical provenance block for a GGUF category artifact."""

    return collect_artifact_provenance(
        repo_root=REPO_ROOT,
        configured_backend=os.environ.get("HIPENGINE_BACKEND", "auto"),
        target_arch=(os.environ.get("HIPENGINE_HIP_ARCH") or "").strip() or None,
        model_path=getattr(args, "model", None),
        quant="gguf_q4_k_m",
        kv_dtype="bf16",
        command=(sys.executable, str(Path(__file__).relative_to(REPO_ROOT)), *sys.argv[1:]),
        build_profile="gguf_mtp_category",
        timing_protocol="child_cycle_stage_wall",
        warmups=None,
        repetitions=1,
    )


def validate_artifact_schema(payload: dict[str, Any], *, label: str, kind: str, schema: int) -> dict[str, Any]:
    if payload.get("kind") != kind:
        raise BenchError(f"{label} requires kind={kind!r}")
    actual_schema = payload.get("schema")
    if type(actual_schema) is not int or actual_schema != schema:
        raise BenchError(f"{label} requires schema={schema}")
    return {"schema": schema, "kind": kind}


def validate_category_summary_schema(summary: dict[str, Any], *, label: str) -> dict[str, Any]:
    return validate_artifact_schema(summary, label=label, kind=MTP_CATEGORY_KIND, schema=MTP_CATEGORY_SCHEMA)


def validate_true_ar_artifact_schema(artifact: dict[str, Any], *, label: str) -> dict[str, Any]:
    schema = validate_artifact_schema(artifact, label=label, kind=TRUE_AR_KIND, schema=TRUE_AR_SCHEMA)
    if artifact.get("status") != "complete":
        raise BenchError(f"{label} requires status='complete'; got {artifact.get('status')!r}")
    return schema


def validate_attached_true_ar_artifact_schema(true_ar: dict[str, Any], *, label: str) -> dict[str, Any]:
    payload = {"kind": true_ar.get("artifact_kind"), "schema": true_ar.get("artifact_schema")}
    return validate_artifact_schema(payload, label=label, kind=TRUE_AR_KIND, schema=TRUE_AR_SCHEMA)


def validate_attached_true_ar_source(true_ar: dict[str, Any], *, label: str) -> str:
    source = true_ar.get("source")
    if not isinstance(source, str) or not source:
        raise BenchError(f"{label} requires non-empty source provenance")
    return source


def require_positive_int(value: Any, *, message: str) -> int:
    if type(value) is not int or value <= 0:
        raise BenchError(message)
    return value


def require_nonnegative_int(value: Any, *, message: str) -> int:
    if type(value) is not int or value < 0:
        raise BenchError(message)
    return value


def validate_repo_provenance(payload: dict[str, Any], *, label: str) -> dict[str, Any]:
    repo = payload.get("repo")
    if not isinstance(repo, dict):
        raise BenchError(f"{label} requires repo provenance metadata")
    missing = [field for field in REPO_PROVENANCE_FIELDS if field not in repo]
    if missing:
        raise BenchError(f"{label} repo provenance missing fields: {missing}")
    if not isinstance(repo.get("repo_root"), str) or not repo["repo_root"]:
        raise BenchError(f"{label} repo provenance requires non-empty repo_root")
    if repo.get("git_commit") is not None and not isinstance(repo.get("git_commit"), str):
        raise BenchError(f"{label} repo provenance git_commit must be a string or null")
    if repo.get("git_branch") is not None and not isinstance(repo.get("git_branch"), str):
        raise BenchError(f"{label} repo provenance git_branch must be a string or null")
    if repo.get("git_tracked_dirty") is not None and not isinstance(repo.get("git_tracked_dirty"), bool):
        raise BenchError(f"{label} repo provenance git_tracked_dirty must be a bool or null")
    if repo.get("git_untracked_count") is not None:
        require_nonnegative_int(
            repo.get("git_untracked_count"),
            message=f"{label} repo provenance git_untracked_count must be a non-negative integer or null",
        )
    return {field: repo.get(field) for field in REPO_PROVENANCE_FIELDS}


def validate_attached_true_ar_repo_matches_summary(summary_repo: dict[str, Any], true_ar_repo: dict[str, Any]) -> None:
    if true_ar_repo["repo_root"] != summary_repo["repo_root"]:
        raise BenchError("objective metrics require attached true_ar_baseline.repo.repo_root to match summary repo_root")
    summary_commit = summary_repo.get("git_commit")
    true_ar_commit = true_ar_repo.get("git_commit")
    if not isinstance(summary_commit, str) or not summary_commit or not isinstance(true_ar_commit, str) or not true_ar_commit:
        raise BenchError("objective metrics require summary and attached true_ar_baseline repo git_commit to be non-empty strings")
    if true_ar_commit != summary_commit:
        raise BenchError("objective metrics require attached true_ar_baseline.repo.git_commit to match summary git_commit")


def canonical_mtp_budget_label(budget_label: str | int) -> str:
    if type(budget_label) is bool:
        raise BenchError(f"objective budget must be a positive MTP budget label like b5, got {budget_label!r}")
    if isinstance(budget_label, int):
        if budget_label <= 0:
            raise BenchError(f"objective budget must be a positive MTP budget label like b5, got {budget_label!r}")
        return f"b{budget_label}"
    text = str(budget_label)
    if text.isdigit():
        value = int(text)
        if value <= 0:
            raise BenchError(f"objective budget must be a positive MTP budget label like b5, got {budget_label!r}")
        return f"b{value}"
    if text.startswith("b") and text[1:].isdigit() and not text[1:].startswith("0"):
        return text
    raise BenchError(f"objective budget must be a positive MTP budget label like b5, got {budget_label!r}")


def summary_mtp_budget_labels(summary: dict[str, Any], *, label: str) -> list[str]:
    totals = summary.get("totals")
    if not isinstance(totals, dict):
        raise BenchError(f"{label} requires summary totals")
    budget_labels: list[str] = []
    for raw_label in totals:
        text = str(raw_label)
        if text == "off":
            continue
        canonical = canonical_mtp_budget_label(raw_label)
        if text != canonical:
            raise BenchError(f"{label} totals row {raw_label!r} must use canonical positive MTP budget label {canonical}")
        budget_labels.append(canonical)
    return sorted(budget_labels, key=lambda item: int(item[1:]))


def validate_claim_flags(payload: dict[str, Any], *, label: str) -> dict[str, bool]:
    performance_claim = payload.get("performance_claim", False)
    speed_claim_eligible = payload.get("speed_claim_eligible", False)
    if type(performance_claim) is not bool:
        raise BenchError(f"{label}.performance_claim must be boolean")
    if type(speed_claim_eligible) is not bool:
        raise BenchError(f"{label}.speed_claim_eligible must be boolean")
    if performance_claim and not speed_claim_eligible:
        raise BenchError(f"{label} performance_claim=true requires speed_claim_eligible=true")
    return {
        "performance_claim": performance_claim,
        "speed_claim_eligible": speed_claim_eligible,
    }


def validate_command_list(commands: Any, *, label: str, allow_empty: bool) -> list[str]:
    if not isinstance(commands, list) or (not commands and not allow_empty):
        requirement = "commands list" if allow_empty else "non-empty commands provenance"
        raise BenchError(f"{label} requires {requirement}")
    out: list[str] = []
    for index, command in enumerate(commands):
        if not isinstance(command, str) or not command.strip():
            raise BenchError(f"{label} commands[{index}] must be a non-empty string")
        out.append(command)
    return out


def validate_command_provenance(payload: dict[str, Any], *, label: str) -> list[str]:
    return validate_command_list(payload.get("commands"), label=label, allow_empty=False)


def validate_sha256_hex(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value.lower()):
        raise BenchError(f"{label} requires 64-character SHA-256 hex")
    return value.lower()


def validate_prompt_id_list(value: Any, *, label: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise BenchError(f"{label} requires a non-empty prompt id list")
    out: list[str] = []
    for index, prompt_id in enumerate(value):
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise BenchError(f"{label}[{index}] must be a non-empty string")
        out.append(prompt_id)
    return out


def validate_category_map_keys(value: dict[Any, Any], *, label: str) -> set[str]:
    keys: set[str] = set()
    for key in value:
        if not isinstance(key, str) or not key:
            raise BenchError(f"{label} category keys must be non-empty strings")
        keys.add(key)
    return keys


def validate_summary_prompt_metadata(summary: dict[str, Any], *, label: str) -> dict[str, Any]:
    prompts = summary.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise BenchError(f"{label} requires non-empty prompt metadata")
    prompt_ids: list[str] = []
    prompt_hashes: dict[str, str] = {}
    prompt_categories: dict[str, str] = {}
    prompt_chars_by_id: dict[str, int] = {}
    categories: list[str] = []
    category_counts: dict[str, int] = defaultdict(int)
    seen: set[str] = set()
    for index, row in enumerate(prompts):
        if not isinstance(row, dict):
            raise BenchError(f"{label} prompts[{index}] must be an object")
        prompt_id = row.get("id")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise BenchError(f"{label} prompts[{index}] requires non-empty id")
        if prompt_id in seen:
            raise BenchError(f"{label} contains duplicate prompt id: {prompt_id}")
        seen.add(prompt_id)
        category = row.get("category")
        if not isinstance(category, str) or not category.strip():
            raise BenchError(f"{label} prompt {prompt_id} requires non-empty category")
        prompt_chars = row.get("prompt_chars")
        if type(prompt_chars) is not int or prompt_chars <= 0:
            raise BenchError(f"{label} prompt {prompt_id} requires positive prompt_chars")
        prompt_hash = validate_sha256_hex(row.get("prompt_sha256"), label=f"{label} prompt {prompt_id}")
        prompt_ids.append(prompt_id)
        prompt_hashes[prompt_id] = prompt_hash
        prompt_categories[prompt_id] = category
        prompt_chars_by_id[prompt_id] = prompt_chars
        categories.append(category)
        category_counts[category] += 1

    summary_categories = summary.get("categories")
    if not isinstance(summary_categories, dict) or not summary_categories:
        raise BenchError(f"{label} requires category summary metadata")
    if set(categories) != validate_category_map_keys(summary_categories, label=f"{label} categories"):
        raise BenchError(f"{label} prompt categories do not match category summary keys")
    for category in sorted(set(categories)):
        category_payload = summary_categories.get(category)
        if not isinstance(category_payload, dict) or not category_payload:
            raise BenchError(f"{label} requires non-empty category metrics for {category}")
    split_contract = (summary.get("splits") or {}).get("contract") if isinstance(summary.get("splits"), dict) else None
    if isinstance(split_contract, dict) and "full_ids" in split_contract:
        full_ids = validate_prompt_id_list(split_contract.get("full_ids"), label=f"{label} splits.contract.full_ids")
        if prompt_ids != full_ids:
            raise BenchError(f"{label} prompt ids must match splits.contract.full_ids")
    return {
        "prompt_count": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "prompt_hashes": prompt_hashes,
        "prompt_categories": prompt_categories,
        "prompt_chars": prompt_chars_by_id,
        "categories": sorted(set(categories)),
        "category_counts": dict(sorted(category_counts.items())),
    }


def validate_default_prompt_fixture_metadata(prompt_metadata: dict[str, Any]) -> None:
    expected_rows = load_prompt_rows(DEFAULT_PROMPTS)
    expected_ids = [str(row["id"]) for row in expected_rows]
    if prompt_metadata.get("prompt_ids") != expected_ids:
        raise BenchError("objective metrics require summary prompts to match the default prompt fixture order")
    for row in expected_rows:
        prompt_id = str(row["id"])
        expected_prompt = str(row["prompt"])
        expected_category = str(row["category"])
        if prompt_metadata["prompt_categories"].get(prompt_id) != expected_category:
            raise BenchError(f"objective metrics require prompt {prompt_id} category to match the default prompt fixture")
        if prompt_metadata["prompt_chars"].get(prompt_id) != len(expected_prompt):
            raise BenchError(f"objective metrics require prompt {prompt_id} length to match the default prompt fixture")
        if prompt_metadata["prompt_hashes"].get(prompt_id) != prompt_sha256(expected_prompt):
            raise BenchError(f"objective metrics require prompt {prompt_id} hash to match the default prompt fixture")


def metric_int(value: Any, *, label: str) -> int:
    if type(value) is not int:
        raise BenchError(f"objective metrics require positive integer {label}")
    if value <= 0:
        raise BenchError(f"objective metrics require positive integer {label}")
    return value


def metric_nonnegative_int(value: Any, *, label: str) -> int:
    if type(value) is not int:
        raise BenchError(f"objective metrics require non-negative integer {label}")
    if value < 0:
        raise BenchError(f"objective metrics require non-negative integer {label}")
    return value


def validate_decode_tps_from_ms(*, output: int, decode_ms_value: Any, decode_tok_s: float, label: str) -> float:
    decode_ms = finite_positive_objective(decode_ms_value, label=f"{label}.decode_ms")
    expected_tps = 1000.0 * output / decode_ms
    if not math.isclose(decode_tok_s, expected_tps, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require {label}.decode_tok_s_weighted to match output/decode_ms")
    return decode_ms


def validate_summary_budget_totals_consistency(
    summary: dict[str, Any],
    *,
    budget_label: str,
    full_row: dict[str, Any],
    true_ar_totals: dict[str, Any],
) -> dict[str, Any]:
    totals = summary.get("totals")
    if not isinstance(totals, dict):
        raise BenchError("objective metrics require summary totals")
    row = totals.get(budget_label)
    if not isinstance(row, dict):
        raise BenchError(f"objective metrics require summary totals.{budget_label}")
    categories = summary.get("categories")
    if not isinstance(categories, dict):
        raise BenchError("objective metrics require category summary metadata")

    required = (
        "prompts",
        "total_output_tokens",
        "total_accepted",
        "total_drafts",
        "decode_ms",
        "decode_tok_s_weighted",
        "accepted_per_output",
        "draft_acceptance",
        "mtp_vs_true_ar_decode_ratio",
        "true_ar_decode_tok_s_weighted",
    )
    missing = [field for field in required if field not in row or row[field] is None]
    if missing:
        raise BenchError(f"objective metrics require summary totals.{budget_label} fields: {missing}")

    prompts = metric_int(row.get("prompts"), label=f"summary totals.{budget_label}.prompts")
    output = metric_int(row.get("total_output_tokens"), label=f"summary totals.{budget_label}.total_output_tokens")
    accepted = metric_nonnegative_int(row.get("total_accepted"), label=f"summary totals.{budget_label}.total_accepted")
    drafts = metric_nonnegative_int(row.get("total_drafts"), label=f"summary totals.{budget_label}.total_drafts")
    if accepted > output:
        raise BenchError(f"objective metrics require summary totals.{budget_label}.total_accepted <= total_output_tokens")
    if accepted > drafts:
        raise BenchError(f"objective metrics require summary totals.{budget_label}.total_accepted <= total_drafts")
    accepted_per_output = finite_unit_interval_objective(row.get("accepted_per_output"), label=f"summary totals.{budget_label}.accepted_per_output")
    draft_acceptance = finite_unit_interval_objective(row.get("draft_acceptance"), label=f"summary totals.{budget_label}.draft_acceptance")
    if not math.isclose(accepted_per_output, accepted / output, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require summary totals.{budget_label}.accepted_per_output to match total counts")
    expected_draft_acceptance = accepted / drafts if drafts else 0.0
    if not math.isclose(draft_acceptance, expected_draft_acceptance, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require summary totals.{budget_label}.draft_acceptance to match total counts")
    decode_tok_s = finite_nonnegative_objective(row.get("decode_tok_s_weighted"), label=f"summary totals.{budget_label}.decode_tok_s_weighted")
    decode_ms = validate_decode_tps_from_ms(
        output=output,
        decode_ms_value=row.get("decode_ms"),
        decode_tok_s=decode_tok_s,
        label=f"summary totals.{budget_label}",
    )
    ratio = finite_nonnegative_objective(row.get("mtp_vs_true_ar_decode_ratio"), label=f"summary totals.{budget_label}.mtp_vs_true_ar_decode_ratio")
    true_ar_tps = finite_positive_objective(row.get("true_ar_decode_tok_s_weighted"), label=f"summary totals.{budget_label}.true_ar_decode_tok_s_weighted")
    if not math.isclose(true_ar_tps, float(true_ar_totals["decode_tok_s_weighted"]), rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require summary totals.{budget_label}.true_ar_decode_tok_s_weighted to match attached true-AR totals")
    if not math.isclose(ratio, decode_tok_s / true_ar_tps, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require summary totals.{budget_label}.mtp_vs_true_ar_decode_ratio to match attached true-AR totals")

    full_prompts = metric_int(full_row.get("prompts"), label=f"full.{budget_label}.prompts")
    full_output = metric_int(full_row.get("total_output_tokens"), label=f"full.{budget_label}.total_output_tokens")
    full_accepted = metric_nonnegative_int(full_row.get("total_accepted"), label=f"full.{budget_label}.total_accepted")
    full_drafts = metric_nonnegative_int(full_row.get("total_drafts"), label=f"full.{budget_label}.total_drafts")
    full_decode_tok_s = finite_nonnegative_objective(full_row.get("decode_tok_s_weighted"), label=f"full.{budget_label}.decode_tok_s_weighted")
    full_decode_ms = finite_positive_objective(full_row.get("decode_ms"), label=f"full.{budget_label}.decode_ms")
    if (prompts, output, accepted, drafts) != (full_prompts, full_output, full_accepted, full_drafts):
        raise BenchError(f"objective metrics require summary totals.{budget_label} counts to match splits.full")
    if not math.isclose(decode_tok_s, full_decode_tok_s, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require summary totals.{budget_label}.decode_tok_s_weighted to match splits.full")
    if not math.isclose(decode_ms, full_decode_ms, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require summary totals.{budget_label}.decode_ms to match splits.full")

    category_prompts = 0
    category_output = 0
    category_accepted = 0
    category_drafts = 0
    category_decode_ms = 0.0
    for category, table in categories.items():
        if not isinstance(table, dict) or not isinstance(table.get(budget_label), dict):
            raise BenchError(f"objective metrics require category {category}.{budget_label} metrics")
        category_row = table[budget_label]
        category_prompts += metric_int(category_row.get("prompts"), label=f"category {category}.{budget_label}.prompts")
        category_output += metric_int(category_row.get("total_output_tokens"), label=f"category {category}.{budget_label}.total_output_tokens")
        category_accepted += metric_nonnegative_int(category_row.get("total_accepted"), label=f"category {category}.{budget_label}.total_accepted")
        category_drafts += metric_nonnegative_int(category_row.get("total_drafts"), label=f"category {category}.{budget_label}.total_drafts")
        category_decode_ms += finite_positive_objective(category_row.get("decode_ms"), label=f"category {category}.{budget_label}.decode_ms")
    if (category_prompts, category_output, category_accepted, category_drafts) != (prompts, output, accepted, drafts):
        raise BenchError(f"objective metrics require summary totals.{budget_label} counts to match category sums")
    if not math.isclose(category_decode_ms, decode_ms, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require summary totals.{budget_label}.decode_ms to match category sum")
    return {
        "prompts": prompts,
        "total_output_tokens": output,
        "total_accepted": accepted,
        "total_drafts": drafts,
        "decode_ms": decode_ms,
        "decode_tok_s_weighted": decode_tok_s,
        "accepted_per_output": accepted_per_output,
        "draft_acceptance": draft_acceptance,
        "mtp_vs_true_ar_decode_ratio": ratio,
        "true_ar_decode_tok_s_weighted": true_ar_tps,
    }


def validate_true_ar_aggregate_row(
    row: dict[str, Any],
    *,
    label: str,
    expected_decode_tokens: int | None = None,
) -> dict[str, Any]:
    prompts = metric_int(row.get("prompts"), label=f"{label}.prompts")
    output = metric_int(row.get("total_output_tokens"), label=f"{label}.total_output_tokens")
    if expected_decode_tokens is not None and output != prompts * expected_decode_tokens:
        raise BenchError(f"objective metrics require {label}.total_output_tokens to match prompts*protocol.decode_tokens")
    decode_ms = finite_positive_objective(row.get("decode_ms"), label=f"{label}.decode_ms")
    decode_tps = finite_positive_objective(row.get("decode_tok_s_weighted"), label=f"{label}.decode_tok_s_weighted")
    expected_tps = 1000.0 * output / decode_ms
    if not math.isclose(decode_tps, expected_tps, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require {label}.decode_tok_s_weighted to match output/decode_ms")
    return {
        "prompts": prompts,
        "total_output_tokens": output,
        "decode_ms": decode_ms,
        "decode_tok_s_weighted": decode_tps,
    }


def validate_split_partition_sums(
    rows: dict[str, dict[str, Any]],
    *,
    label: str,
    count_fields: tuple[str, ...],
) -> None:
    full = rows.get("full")
    train = rows.get("train")
    heldout = rows.get("heldout")
    if not isinstance(full, dict) or not isinstance(train, dict) or not isinstance(heldout, dict):
        raise BenchError(f"objective metrics require {label} full/train/heldout rows")
    for field in count_fields:
        if full[field] != train[field] + heldout[field]:
            raise BenchError(f"objective metrics require {label}.{field} train+heldout sum to match full")
    if not math.isclose(full["decode_ms"], train["decode_ms"] + heldout["decode_ms"], rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"objective metrics require {label}.decode_ms train+heldout sum to match full")


def validate_true_ar_totals_consistency(true_ar: dict[str, Any], *, expected_decode_tokens: int) -> dict[str, Any]:
    totals = true_ar.get("totals")
    if not isinstance(totals, dict):
        raise BenchError("objective metrics require attached true_ar_baseline.totals")
    splits = true_ar.get("splits")
    if not isinstance(splits, dict) or not isinstance(splits.get("full"), dict):
        raise BenchError("objective metrics require attached true_ar_baseline.splits.full")
    categories = true_ar.get("categories")
    if not isinstance(categories, dict) or not categories:
        raise BenchError("objective metrics require attached true_ar_baseline.categories")
    validate_category_map_keys(categories, label="attached true_ar_baseline.categories")

    total_row = validate_true_ar_aggregate_row(
        totals,
        label="attached true_ar_baseline.totals",
        expected_decode_tokens=expected_decode_tokens,
    )
    total_prompts = total_row["prompts"]
    total_output = total_row["total_output_tokens"]
    total_decode_ms = total_row["decode_ms"]
    total_decode_tps = total_row["decode_tok_s_weighted"]

    full = splits["full"]
    full_row = validate_true_ar_aggregate_row(
        full,
        label="attached true_ar_baseline.splits.full",
        expected_decode_tokens=expected_decode_tokens,
    )
    full_prompts = full_row["prompts"]
    full_output = full_row["total_output_tokens"]
    full_decode_ms = full_row["decode_ms"]
    full_decode_tps = full_row["decode_tok_s_weighted"]
    if full_prompts != total_prompts or full_output != total_output:
        raise BenchError("objective metrics require attached true_ar_baseline.totals to match splits.full counts")
    if not math.isclose(full_decode_ms, total_decode_ms, rel_tol=1e-9, abs_tol=1e-12) or not math.isclose(full_decode_tps, total_decode_tps, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError("objective metrics require attached true_ar_baseline.totals to match splits.full timing")

    category_prompts = 0
    category_output = 0
    category_decode_ms = 0.0
    for category, row in categories.items():
        if not isinstance(row, dict):
            raise BenchError(f"objective metrics require attached true_ar_baseline.categories.{category}")
        category_row = validate_true_ar_aggregate_row(
            row,
            label=f"attached true_ar_baseline.categories.{category}",
            expected_decode_tokens=expected_decode_tokens,
        )
        category_prompts += category_row["prompts"]
        category_output += category_row["total_output_tokens"]
        category_decode_ms += category_row["decode_ms"]
    if category_prompts != total_prompts or category_output != total_output:
        raise BenchError("objective metrics require attached true_ar_baseline.totals to match category count sums")
    if not math.isclose(category_decode_ms, total_decode_ms, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError("objective metrics require attached true_ar_baseline.totals.decode_ms to match category sum")
    return {
        "prompts": total_prompts,
        "total_output_tokens": total_output,
        "decode_ms": total_decode_ms,
        "decode_tok_s_weighted": total_decode_tps,
    }


def validate_summary_category_budget_metrics(
    summary: dict[str, Any],
    *,
    label: str,
    budget_label: str,
    category_counts: dict[str, int],
    true_ar: dict[str, Any],
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    categories_payload = summary.get("categories")
    if not isinstance(categories_payload, dict):
        raise BenchError(f"{label} requires category summary metadata")
    true_ar_categories = true_ar.get("categories")
    if not isinstance(true_ar_categories, dict):
        raise BenchError("objective metrics require attached true_ar_baseline.categories")
    if set(category_counts) != validate_category_map_keys(categories_payload, label=f"{label} categories"):
        raise BenchError(f"{label} prompt categories do not match category summary keys")
    if set(category_counts) != validate_category_map_keys(true_ar_categories, label="attached true_ar_baseline.categories"):
        raise BenchError("objective metrics require attached true_ar_baseline.categories to match summary categories")
    category_metrics: dict[str, dict[str, Any]] = {}
    for category, expected_count in sorted(category_counts.items()):
        table = categories_payload.get(category)
        if not isinstance(table, dict):
            raise BenchError(f"{label} requires category summary metadata for {category}")
        row = table.get(budget_label)
        if not isinstance(row, dict):
            raise BenchError(f"{label} category {category} requires {budget_label} metrics")
        true_ar_category = true_ar_categories.get(category)
        if not isinstance(true_ar_category, dict):
            raise BenchError(f"objective metrics require attached true_ar_baseline.categories.{category}")
        required = (
            "accepted_per_output",
            "draft_acceptance",
            "decode_ms",
            "decode_tok_s_weighted",
            "mtp_vs_true_ar_decode_ratio",
            "prompts",
            "total_output_tokens",
            "total_accepted",
            "total_drafts",
        )
        missing = [field for field in required if field not in row or row[field] is None]
        if missing:
            raise BenchError(f"{label} category {category}.{budget_label} missing fields: {missing}")
        prompts_count = metric_int(row.get("prompts"), label=f"{label} category {category}.{budget_label}.prompts")
        if prompts_count != expected_count:
            raise BenchError(f"{label} category {category}.{budget_label}.prompts must match prompt metadata")
        output = metric_int(row.get("total_output_tokens"), label=f"{label} category {category}.{budget_label}.total_output_tokens")
        accepted = metric_nonnegative_int(row.get("total_accepted"), label=f"{label} category {category}.{budget_label}.total_accepted")
        drafts = metric_nonnegative_int(row.get("total_drafts"), label=f"{label} category {category}.{budget_label}.total_drafts")
        if accepted > output:
            raise BenchError(f"{label} category {category}.{budget_label}.total_accepted <= total_output_tokens")
        if accepted > drafts:
            raise BenchError(f"{label} category {category}.{budget_label}.total_accepted <= total_drafts")
        true_ar_prompts_count = metric_int(
            true_ar_category.get("prompts"),
            label=f"attached true_ar_baseline.categories.{category}.prompts",
        )
        if true_ar_prompts_count != expected_count:
            raise BenchError(f"objective metrics require attached true_ar_baseline.categories.{category}.prompts to match prompt metadata")
        accepted_per_output = finite_unit_interval_objective(row["accepted_per_output"], label=f"{label} category {category}.{budget_label}.accepted_per_output")
        draft_acceptance = finite_unit_interval_objective(row["draft_acceptance"], label=f"{label} category {category}.{budget_label}.draft_acceptance")
        if not math.isclose(accepted_per_output, accepted / output, rel_tol=1e-9, abs_tol=1e-12):
            raise BenchError(f"objective metrics require {label} category {category}.{budget_label}.accepted_per_output to match category counts")
        expected_draft_acceptance = accepted / drafts if drafts else 0.0
        if not math.isclose(draft_acceptance, expected_draft_acceptance, rel_tol=1e-9, abs_tol=1e-12):
            raise BenchError(f"objective metrics require {label} category {category}.{budget_label}.draft_acceptance to match category counts")
        decode_tok_s = finite_nonnegative_objective(row["decode_tok_s_weighted"], label=f"{label} category {category}.{budget_label}.decode_tok_s_weighted")
        decode_ms = validate_decode_tps_from_ms(
            output=output,
            decode_ms_value=row["decode_ms"],
            decode_tok_s=decode_tok_s,
            label=f"{label} category {category}.{budget_label}",
        )
        ratio = finite_nonnegative_objective(row["mtp_vs_true_ar_decode_ratio"], label=f"{label} category {category}.{budget_label}.mtp_vs_true_ar_decode_ratio")
        true_ar_tok_s = finite_positive_objective(
            true_ar_category.get("decode_tok_s_weighted"),
            label=f"attached true_ar_baseline.categories.{category}.decode_tok_s_weighted",
        )
        expected_ratio = decode_tok_s / true_ar_tok_s
        if not math.isclose(ratio, expected_ratio, rel_tol=1e-9, abs_tol=1e-12):
            raise BenchError(
                f"objective metrics require category {category}.{budget_label}.mtp_vs_true_ar_decode_ratio to match attached true_ar_baseline.categories.{category}"
            )
        category_metrics[category] = {
            "accepted_per_output": accepted_per_output,
            "draft_acceptance": draft_acceptance,
            "decode_tok_s_weighted": decode_tok_s,
            "mtp_vs_true_ar_decode_ratio": ratio,
            "prompts": prompts_count,
            "total_output_tokens": output,
            "total_accepted": accepted,
            "total_drafts": drafts,
            "decode_ms": decode_ms,
        }
    return dict(sorted(category_counts.items())), dict(sorted(category_metrics.items()))


def build_summary_path_arg(value: Any, *, field: str) -> str:
    if isinstance(value, Path):
        text = str(value)
    elif isinstance(value, str):
        text = value
    else:
        raise BenchError(f"build summary args.{field} must be a non-empty string or Path")
    if not text:
        raise BenchError(f"build summary args.{field} must be a non-empty string or Path")
    return text


def build_summary_cycles_arg(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise BenchError("build summary args.cycles must be a positive integer")
    return value


def normalize_protocol_path(value: Any) -> str:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve(strict=False))


def normalize_quant_label(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BenchError("quant protocol metadata requires non-empty quant")
    label = " ".join(value.split())
    suffix = " with MTP blocks"
    if label.endswith(suffix):
        label = label[: -len(suffix)].strip()
    return label


def validate_true_ar_timing_protocol_metadata(
    timing: Any, *, label: str, decode_tokens: Any = None,
) -> dict[str, Any]:
    if not isinstance(timing, dict):
        raise BenchError(f"{label} requires production timing_protocol metadata")
    for field, expected in TRUE_AR_PRODUCTION_TIMING_REQUIRED.items():
        value = timing.get(field)
        if value is not expected:
            raise BenchError(f"{label} requires timing_protocol.{field}={expected!r}; got {value!r}")
    path = timing.get("decode_path")
    if path not in ("graph_replay", "eager_step"):
        raise BenchError(f"{label} requires timing_protocol.decode_path='graph_replay' or 'eager_step'; got {path!r}")
    graph = path == "graph_replay"
    # Old graph artifacts can still be checked from their effective route, but
    # eager timing needs an explicit production-admission reason, not an opt-out.
    admission_fields = ("graph_replay_requested", "effective_decode_graph_min_replay_steps")
    has_admission = any(field in timing for field in admission_fields)
    if not graph or has_admission:
        if timing.get("graph_replay_requested") is not True:
            raise BenchError(f"{label} requires timing_protocol.graph_replay_requested=True")
        if admission_fields[1] not in timing:
            raise BenchError(f"{label} requires timing_protocol.{admission_fields[1]}")
        minimum = timing[admission_fields[1]]
        if minimum is not None and (type(minimum) is not int or minimum <= 0):
            raise BenchError(f"{label} requires a positive integer or null graph replay minimum")
        if type(decode_tokens) is not int or decode_tokens <= 0:
            raise BenchError(f"{label} requires positive decode_tokens for graph admission")
        expected_graph = minimum is not None and decode_tokens >= minimum
        if graph != expected_graph:
            raise BenchError(f"{label} decode_path contradicts backend graph admission for decode_tokens={decode_tokens}")
    route_fields = {
        "graph_replay_decode": graph,
        "graph_steps_per_replay": 1 if graph else 0,
        "graph_capture_in_decode_ms": graph,
    }
    for field, expected in route_fields.items():
        value = timing.get(field)
        if type(value) is not type(expected) or value != expected:
            raise BenchError(f"{label} requires timing_protocol.{field}={expected!r}; got {value!r}")
    fields = ("decode_path", *route_fields, *TRUE_AR_PRODUCTION_TIMING_REQUIRED)
    normalized = {field: timing[field] for field in fields}
    if has_admission:
        normalized.update({field: timing[field] for field in admission_fields})
    return normalized


def validate_true_ar_protocol_metadata(*, artifact: dict[str, Any], args: argparse.Namespace, prompt_count: int, expected_quant: str) -> dict[str, Any]:
    missing = [field for field in TRUE_AR_PROTOCOL_FIELDS if field not in artifact]
    if missing:
        raise BenchError(f"true AR baseline artifact protocol metadata missing fields: {missing}")
    model = artifact.get("model")
    if not isinstance(model, str) or not model:
        raise BenchError("true AR baseline artifact protocol metadata requires non-empty model")
    quant = artifact.get("quant")
    quant_normalized = normalize_quant_label(quant)
    expected_quant_normalized = normalize_quant_label(expected_quant)
    if quant_normalized != expected_quant_normalized:
        raise BenchError(f"true AR quant mismatch: {quant!r} != {expected_quant!r}")
    prompt_file = artifact.get("prompt_file")
    if not isinstance(prompt_file, str) or not prompt_file:
        raise BenchError("true AR baseline artifact protocol metadata requires non-empty prompt_file")
    artifact_prompt_count = require_positive_int(
        artifact.get("prompt_count"),
        message="true AR baseline artifact protocol metadata requires positive prompt_count",
    )
    decode_tokens = require_positive_int(
        artifact.get("decode_tokens"),
        message="true AR baseline artifact protocol metadata requires positive decode_tokens",
    )
    warmup_decode_tokens = require_nonnegative_int(
        artifact.get("warmup_decode_tokens"),
        message="true AR baseline artifact protocol metadata requires non-negative warmup_decode_tokens",
    )
    if artifact_prompt_count != prompt_count:
        raise BenchError(f"true AR prompt_count mismatch: {artifact_prompt_count} != {prompt_count}")
    model_normalized = normalize_protocol_path(model)
    expected_model_normalized = normalize_protocol_path(getattr(args, "model"))
    if model_normalized != expected_model_normalized:
        raise BenchError(f"true AR model path mismatch: {model!r} != {str(getattr(args, 'model'))!r}")
    prompt_file_normalized = normalize_protocol_path(prompt_file)
    expected_prompt_file_normalized = normalize_protocol_path(getattr(args, "prompts"))
    if prompt_file_normalized != expected_prompt_file_normalized:
        raise BenchError(f"true AR prompt_file mismatch: {prompt_file!r} != {str(getattr(args, 'prompts'))!r}")
    timing_protocol = validate_true_ar_timing_protocol_metadata(
        artifact.get("timing_protocol"),
        label="true AR baseline artifact",
        decode_tokens=decode_tokens,
    )
    return {
        "model": model,
        "model_normalized": model_normalized,
        "quant": quant,
        "quant_normalized": quant_normalized,
        "prompt_file": prompt_file,
        "prompt_file_normalized": prompt_file_normalized,
        "decode_tokens": decode_tokens,
        "warmup_decode_tokens": warmup_decode_tokens,
        "prompt_count": artifact_prompt_count,
        "timing_protocol": timing_protocol,
    }


def validate_attached_true_ar_timing_protocol(true_ar: dict[str, Any], *, label: str) -> dict[str, Any]:
    return validate_true_ar_timing_protocol_metadata(
        true_ar.get("timing_protocol"), label=label,
        decode_tokens=(true_ar.get("protocol") or {}).get("decode_tokens"),
    )


def validate_attached_true_ar_baseline_flags(true_ar: dict[str, Any]) -> None:
    if true_ar.get("true_autoregressive_path") is not True:
        raise BenchError("objective metrics require attached true_ar_baseline.true_autoregressive_path=true")
    if true_ar.get("same_prompt_suite") is not True:
        raise BenchError("objective metrics require attached true_ar_baseline.same_prompt_suite=true")
    if true_ar.get("same_timing_protocol") is not True:
        raise BenchError("objective metrics require attached true_ar_baseline.same_timing_protocol=true")


def validate_attached_true_ar_protocol(true_ar: dict[str, Any], *, label: str) -> dict[str, Any]:
    protocol = true_ar.get("protocol")
    if not isinstance(protocol, dict):
        raise BenchError(f"{label} requires true AR protocol metadata")
    for field in ("model", "model_normalized", "quant", "quant_normalized", "prompt_file", "prompt_file_normalized"):
        if not isinstance(protocol.get(field), str) or not protocol[field]:
            raise BenchError(f"{label} protocol metadata requires non-empty {field}")
    model_normalized = normalize_protocol_path(protocol["model"])
    if protocol["model_normalized"] != model_normalized:
        raise BenchError(f"{label} protocol metadata model_normalized must match model")
    quant_normalized = normalize_quant_label(protocol["quant"])
    if protocol["quant_normalized"] != quant_normalized:
        raise BenchError(f"{label} protocol metadata quant_normalized must match quant")
    prompt_file_normalized = normalize_protocol_path(protocol["prompt_file"])
    if protocol["prompt_file_normalized"] != prompt_file_normalized:
        raise BenchError(f"{label} protocol metadata prompt_file_normalized must match prompt_file")
    prompt_count = require_positive_int(
        protocol.get("prompt_count"),
        message=f"{label} protocol metadata requires positive prompt_count",
    )
    decode_tokens = require_positive_int(
        protocol.get("decode_tokens"),
        message=f"{label} protocol metadata requires positive decode_tokens",
    )
    warmup_decode_tokens = require_nonnegative_int(
        protocol.get("warmup_decode_tokens"),
        message=f"{label} protocol metadata requires non-negative warmup_decode_tokens",
    )
    return {
        "model": protocol["model"],
        "model_normalized": model_normalized,
        "quant": protocol["quant"],
        "quant_normalized": quant_normalized,
        "prompt_file": protocol["prompt_file"],
        "prompt_file_normalized": prompt_file_normalized,
        "decode_tokens": decode_tokens,
        "warmup_decode_tokens": warmup_decode_tokens,
        "prompt_count": prompt_count,
    }


def validate_attached_true_ar_protocol_matches_summary(
    summary: dict[str, Any],
    *,
    summary_prompts: dict[str, Any],
    true_ar_protocol: dict[str, Any],
) -> None:
    summary_model = summary.get("model")
    if not isinstance(summary_model, str) or not summary_model:
        raise BenchError("objective metrics require summary model to be a non-empty string")
    if true_ar_protocol["model_normalized"] != normalize_protocol_path(summary_model):
        raise BenchError("objective metrics require attached true_ar_baseline.protocol.model to match summary model")
    summary_quant = summary.get("quant")
    if not isinstance(summary_quant, str) or not summary_quant:
        raise BenchError("objective metrics require summary quant to be a non-empty string")
    if true_ar_protocol["quant_normalized"] != normalize_quant_label(summary_quant):
        raise BenchError("objective metrics require attached true_ar_baseline.protocol.quant to match summary quant")
    summary_prompt_file = summary.get("prompt_file")
    if not isinstance(summary_prompt_file, str) or not summary_prompt_file:
        raise BenchError("objective metrics require summary prompt_file to be a non-empty string")
    if true_ar_protocol["prompt_file_normalized"] != normalize_protocol_path(summary_prompt_file):
        raise BenchError("objective metrics require attached true_ar_baseline.protocol.prompt_file to match summary prompt_file")
    if true_ar_protocol["prompt_count"] != summary_prompts["prompt_count"]:
        raise BenchError("objective metrics require attached true_ar_baseline.protocol.prompt_count to match summary prompt count")


def run_one(
    *,
    python: str,
    model: Path,
    prompt: str,
    budget: int,
    cycles: int,
    max_output_tokens: int,
    output: Path,
    log_path: Path,
    extra_args: list[str],
    dry_run: bool,
) -> dict[str, Any] | None:
    cmd = build_one_command(
        python=python,
        model=model,
        prompt=prompt,
        budget=budget,
        cycles=cycles,
        max_output_tokens=max_output_tokens,
        output=output,
        extra_args=extra_args,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        return {"command": quote_command(cmd), "output": str(output), "log": str(log_path)}
    started = time.perf_counter()
    if os.environ.get("HIPENGINE_MTP_BENCH_CACHE_SESSION") == "1":
        # Load-once path: call gguf_mtp_bench.main() IN-PROCESS so its opt-in
        # resident-session cache is reused across every (prompt, budget) instead
        # of reloading the ~20GB model per subprocess. Bench stdout -> log file.
        import contextlib
        import importlib

        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        bench = importlib.import_module("gguf_mtp_bench")
        argv = cmd[2:]  # strip [python, "scripts/gguf_mtp_bench.py"]
        with log_path.open("w", encoding="utf-8") as log_file:
            with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
                try:
                    bench.main(argv)
                except SystemExit as exc:
                    if int(exc.code or 0) != 0:
                        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                        raise BenchError(
                            f"in-process gguf_mtp_bench exited {exc.code}: {quote_command(cmd)}\n"
                            + "\n".join(tail)
                        )
        wall = time.perf_counter() - started
        data = json.loads(output.read_text(encoding="utf-8"))
        data.setdefault("wrapper", {})["subprocess_wall_seconds"] = wall
        data["wrapper"]["command"] = quote_command(cmd) + "  [in-process load-once]"
        data["wrapper"]["log"] = str(log_path)
        return data
    with log_path.open("w", encoding="utf-8") as log_file:
        completed = subprocess.run(cmd, cwd=REPO_ROOT, text=True, stdout=log_file, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - started
    if completed.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        raise BenchError(f"command failed with {completed.returncode}: {quote_command(cmd)}\n" + "\n".join(tail))
    data = json.loads(output.read_text(encoding="utf-8"))
    data.setdefault("wrapper", {})["subprocess_wall_seconds"] = wall
    data["wrapper"]["command"] = quote_command(cmd)
    data["wrapper"]["log"] = str(log_path)
    return data


def build_one_command(
    *,
    python: str,
    model: Path,
    prompt: str,
    budget: int,
    cycles: int,
    max_output_tokens: int = 0,
    output: Path,
    extra_args: list[str],
) -> list[str]:
    cmd = [
        python,
        "scripts/gguf_mtp_bench.py",
        "--model",
        str(model),
        "--draft-n-max",
        str(budget),
        "--cycles",
        str(cycles),
        "--prompt",
        prompt,
        "--output",
        str(output),
    ]
    if int(max_output_tokens) > 0:
        cmd += ["--max-output-tokens", str(int(max_output_tokens))]
    cmd.extend(extra_args)
    return cmd


def quote_command(cmd: list[str]) -> str:
    return " ".join(shell_quote(part) for part in cmd)


def shell_quote(value: str) -> str:
    if value and all(ch.isalnum() or ch in "@%_+=:,./-" for ch in value):
        return value
    return "'" + value.replace("'", "'\\''") + "'"


def cycle_sum(row: dict[str, Any], key: str) -> float:
    return float(sum(float(c.get(key, 0.0) or 0.0) for c in row.get("cycles", [])))


def cycle_int_sum(row: dict[str, Any], key: str) -> int:
    total = 0
    for index, cycle in enumerate(row.get("cycles", [])):
        value = cycle.get(key, 0)
        if type(value) is not int:
            prompt_id = str(row.get("prompt_id") or row.get("suite_id") or row.get("id") or "<unknown>")
            raise BenchError(f"cycle {index} for {prompt_id} {key} must be a non-negative integer")
        if value < 0:
            prompt_id = str(row.get("prompt_id") or row.get("suite_id") or row.get("id") or "<unknown>")
            raise BenchError(f"cycle {index} for {prompt_id} {key} must be a non-negative integer")
        total += int(value)
    return total


def _bump_hist(hist: dict[str, int], value: int) -> None:
    key = str(int(value))
    hist[key] = hist.get(key, 0) + 1


def _cycle_int_value(row: dict[str, Any], cycle: dict[str, Any], index: int, key: str) -> int:
    value = cycle.get(key, 0)
    if type(value) is not int:
        prompt_id = str(row.get("prompt_id") or row.get("suite_id") or row.get("id") or "<unknown>")
        raise BenchError(f"cycle {index} for {prompt_id} {key} must be a non-negative integer")
    if value < 0:
        prompt_id = str(row.get("prompt_id") or row.get("suite_id") or row.get("id") or "<unknown>")
        raise BenchError(f"cycle {index} for {prompt_id} {key} must be a non-negative integer")
    return int(value)


def combine_cycle_histograms(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    histograms: dict[str, dict[str, int]] = {
        "generated_draft_tokens": {},
        "accepted_draft_tokens": {},
        "visible_output_tokens": {},
        "target_verify_layer_passes": {},
        "target_verify_rows_evaluated": {},
        "target_verify_block_rows": {},
        "target_verify_replay_rows": {},
        "target_verify_direct_commit_rows": {},
        "target_verify_discarded_rows": {},
        "target_verify_rows_minus_visible_output": {},
    }
    for row in rows:
        for index, cycle in enumerate(row.get("cycles", [])):
            if not isinstance(cycle, dict):
                continue
            visible = _cycle_int_value(row, cycle, index, "visible_output_tokens")
            target_rows = _cycle_int_value(row, cycle, index, "target_verify_rows_evaluated")
            _bump_hist(histograms["generated_draft_tokens"], _cycle_int_value(row, cycle, index, "generated_draft_tokens"))
            _bump_hist(histograms["accepted_draft_tokens"], _cycle_int_value(row, cycle, index, "accepted_draft_tokens"))
            _bump_hist(histograms["visible_output_tokens"], visible)
            _bump_hist(histograms["target_verify_layer_passes"], _cycle_int_value(row, cycle, index, "target_verify_layer_passes"))
            _bump_hist(histograms["target_verify_rows_evaluated"], target_rows)
            _bump_hist(histograms["target_verify_block_rows"], _cycle_int_value(row, cycle, index, "target_verify_block_rows"))
            _bump_hist(histograms["target_verify_replay_rows"], _cycle_int_value(row, cycle, index, "target_verify_replay_rows"))
            _bump_hist(
                histograms["target_verify_direct_commit_rows"],
                _cycle_int_value(row, cycle, index, "target_verify_direct_commit_rows"),
            )
            _bump_hist(histograms["target_verify_discarded_rows"], _cycle_int_value(row, cycle, index, "target_verify_discarded_rows"))
            if "target_verify_rows_evaluated" in cycle:
                _bump_hist(histograms["target_verify_rows_minus_visible_output"], target_rows - visible)
    return histograms


def cycle_stage_timing_sums(row: dict[str, Any]) -> tuple[int, float, dict[str, float]]:
    wall_count = 0
    wall_total = 0.0
    stage_totals: dict[str, float] = {}
    prompt_id = str(row.get("prompt_id") or row.get("suite_id") or row.get("id") or "<unknown>")
    for index, cycle in enumerate(row.get("cycles", [])):
        if not isinstance(cycle, dict):
            continue
        if "cycle_wall_ms" in cycle:
            wall_total += finite_float(cycle.get("cycle_wall_ms"), prompt_id=prompt_id, field=f"cycles[{index}].cycle_wall_ms")
            wall_count += 1
        stage_raw = cycle.get("stage_timings_ms")
        if stage_raw is None:
            continue
        if not isinstance(stage_raw, dict):
            raise BenchError(f"cycle {index} for {prompt_id} stage_timings_ms must be an object")
        for name, value in stage_raw.items():
            if not isinstance(name, str) or not name:
                raise BenchError(f"cycle {index} for {prompt_id} stage_timings_ms keys must be non-empty strings")
            stage_totals[name] = stage_totals.get(name, 0.0) + finite_float(
                value,
                prompt_id=prompt_id,
                field=f"cycles[{index}].stage_timings_ms.{name}",
            )
    return wall_count, wall_total, stage_totals


def combine_stage_timing_sums(rows: list[dict[str, Any]]) -> tuple[int, float, dict[str, float]]:
    wall_count = 0
    wall_total = 0.0
    stage_totals: dict[str, float] = {}
    for row in rows:
        row_wall_count, row_wall_total, row_stage_totals = cycle_stage_timing_sums(row)
        wall_count += row_wall_count
        wall_total += row_wall_total
        for name, value in row_stage_totals.items():
            stage_totals[name] = stage_totals.get(name, 0.0) + value
    return wall_count, wall_total, dict(sorted(stage_totals.items()))


def finite_float(value: Any, *, prompt_id: str, field: str) -> float:
    if type(value) not in (int, float):
        raise BenchError(f"non-numeric timing field {field} for {prompt_id}: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise BenchError(f"non-finite timing field {field} for {prompt_id}: {value!r}")
    if result < 0.0:
        raise BenchError(f"negative timing field {field} for {prompt_id}: {value!r}")
    return result


def finite_nonnegative_objective(value: Any, *, label: str) -> float:
    if type(value) not in (int, float):
        raise BenchError(f"objective metrics require finite non-negative {label}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise BenchError(f"objective metrics require finite non-negative {label}")
    return result


def finite_positive_objective(value: Any, *, label: str) -> float:
    result = finite_nonnegative_objective(value, label=label)
    if result <= 0.0:
        raise BenchError(f"objective metrics require positive {label}")
    return result


def finite_unit_interval_objective(value: Any, *, label: str) -> float:
    result = finite_nonnegative_objective(value, label=label)
    if result > 1.0:
        raise BenchError(f"objective metrics require 0<= {label} <=1")
    return result


def validate_mtp_row_timing_protocol(row: dict[str, Any], *, prompt_id: str) -> None:
    workload = row.get("workload")
    if not isinstance(workload, dict):
        raise BenchError(f"raw row {prompt_id} requires workload timing/protocol metadata")
    required = {
        "decode_repack": True,
        "use_wmma_prefill": True,
        "use_gemv_decode": True,
        "effective_use_wmma_prefill": True,
        "effective_use_gemv_decode": True,
    }
    for field, expected in required.items():
        value = workload.get(field)
        if value != expected:
            raise BenchError(f"raw row {prompt_id} requires workload.{field}={expected!r}; got {value!r}")


def validate_metric_row(row: dict[str, Any], *, expected_cycles: int | None = None) -> None:
    metrics = row.get("metrics")
    if not isinstance(metrics, dict):
        raise BenchError("category row missing metrics")
    prompt_id = str(row.get("prompt_id") or row.get("suite_id") or row.get("id") or "<unknown>")
    validate_mtp_row_timing_protocol(row, prompt_id=prompt_id)
    total_output = require_positive_int(
        metrics.get("total_output_tokens"),
        message=f"non-positive output token count for {prompt_id}: {metrics.get('total_output_tokens')!r}",
    )
    total_accepted = require_nonnegative_int(
        metrics.get("total_accepted"),
        message=f"negative metric in row {prompt_id}: accepted={metrics.get('total_accepted')!r}, drafts={metrics.get('total_drafts')!r}",
    )
    total_drafts = require_nonnegative_int(
        metrics.get("total_drafts"),
        message=f"invalid draft token count in row {prompt_id}: drafts={metrics.get('total_drafts')!r}",
    )
    if total_accepted > total_output:
        raise BenchError(f"accepted draft tokens exceed output tokens for {prompt_id}: {total_accepted} > {total_output}")
    if total_accepted > total_drafts:
        raise BenchError(f"accepted draft tokens exceed proposed drafts for {prompt_id}: {total_accepted} > {total_drafts}")

    cycles = row.get("cycles")
    if not isinstance(cycles, list) or not cycles:
        raise BenchError(f"category row missing non-empty cycles for {prompt_id}")
    if expected_cycles is not None and len(cycles) != expected_cycles:
        raise BenchError(f"raw row {prompt_id} cycles length must match build summary args.cycles={expected_cycles}")
    total_ar_ms = 0.0
    total_mtp_ms = 0.0
    total_visible_output = 0
    total_generated_drafts = 0
    total_cycle_accepted = 0
    for index, cycle in enumerate(cycles):
        if not isinstance(cycle, dict):
            raise BenchError(f"cycle {index} for {prompt_id} is not an object")
        if "visible_output_tokens" not in cycle:
            raise BenchError(f"cycle {index} for {prompt_id} missing visible_output_tokens")
        if "generated_draft_tokens" not in cycle:
            raise BenchError(f"cycle {index} for {prompt_id} missing generated_draft_tokens")
        if "accepted_draft_tokens" not in cycle:
            raise BenchError(f"cycle {index} for {prompt_id} missing accepted_draft_tokens")
        if "ar_decode_ms" not in cycle:
            raise BenchError(f"cycle {index} for {prompt_id} missing ar_decode_ms")
        if "mtp_draft_ms" not in cycle:
            raise BenchError(f"cycle {index} for {prompt_id} missing mtp_draft_ms")
        visible_output = require_positive_int(
            cycle.get("visible_output_tokens"),
            message=f"cycle {index} for {prompt_id} visible_output_tokens must be a positive integer",
        )
        generated_drafts = require_nonnegative_int(
            cycle.get("generated_draft_tokens"),
            message=f"cycle {index} for {prompt_id} generated_draft_tokens must be a non-negative integer",
        )
        accepted_drafts = require_nonnegative_int(
            cycle.get("accepted_draft_tokens"),
            message=f"cycle {index} for {prompt_id} accepted_draft_tokens must be a non-negative integer",
        )
        if accepted_drafts > generated_drafts:
            raise BenchError(f"cycle {index} for {prompt_id} accepted_draft_tokens exceeds generated_draft_tokens")
        ar_ms = finite_float(cycle.get("ar_decode_ms"), prompt_id=prompt_id, field=f"cycles[{index}].ar_decode_ms")
        mtp_ms = finite_float(cycle.get("mtp_draft_ms"), prompt_id=prompt_id, field=f"cycles[{index}].mtp_draft_ms")
        if ar_ms < 0.0 or mtp_ms < 0.0:
            raise BenchError(f"negative timing in row {prompt_id}: ar_decode_ms={ar_ms}, mtp_draft_ms={mtp_ms}")
        total_visible_output += visible_output
        total_generated_drafts += generated_drafts
        total_cycle_accepted += accepted_drafts
        total_ar_ms += ar_ms
        total_mtp_ms += mtp_ms
    if total_visible_output != total_output:
        raise BenchError(f"metrics.total_output_tokens for {prompt_id} must match sum of cycle visible_output_tokens")
    if total_generated_drafts != total_drafts:
        raise BenchError(f"metrics.total_drafts for {prompt_id} must match sum of cycle generated_draft_tokens")
    if total_cycle_accepted != total_accepted:
        raise BenchError(f"metrics.total_accepted for {prompt_id} must match sum of cycle accepted_draft_tokens")
    if total_ar_ms <= 0.0:
        raise BenchError(f"non-positive total ar_decode_ms for {prompt_id}: {total_ar_ms}")

    expected_total_cycle_ms = total_ar_ms + total_mtp_ms
    total_cycle_raw = metrics.get("total_cycle_ms")
    total_cycle_ms = finite_float(total_cycle_raw, prompt_id=prompt_id, field="metrics.total_cycle_ms") if total_cycle_raw is not None else expected_total_cycle_ms
    if total_cycle_ms <= 0.0:
        raise BenchError(f"non-positive total_cycle_ms for {prompt_id}: {total_cycle_ms}")
    if not math.isclose(total_cycle_ms, expected_total_cycle_ms, rel_tol=1e-9, abs_tol=1e-12):
        raise BenchError(f"metrics.total_cycle_ms for {prompt_id} must match sum of cycle timings")


def aggregate_rows(rows: list[dict[str, Any]], *, off_tps: float | None = None, expected_cycles: int | None = None) -> dict[str, Any]:
    for row in rows:
        validate_metric_row(row, expected_cycles=expected_cycles)
    total_output = sum(int(row["metrics"]["total_output_tokens"]) for row in rows)
    total_accepted = sum(int(row["metrics"]["total_accepted"]) for row in rows)
    total_drafts = sum(int(row["metrics"]["total_drafts"]) for row in rows)
    total_cycle_ms = sum(float(row["metrics"].get("total_cycle_ms") or cycle_sum(row, "ar_decode_ms") + cycle_sum(row, "mtp_draft_ms")) for row in rows)
    total_ar_ms = sum(cycle_sum(row, "ar_decode_ms") for row in rows)
    target_verify_layer_passes = sum(cycle_int_sum(row, "target_verify_layer_passes") for row in rows)
    target_verify_rows_evaluated = sum(cycle_int_sum(row, "target_verify_rows_evaluated") for row in rows)
    target_verify_serial_rows = sum(cycle_int_sum(row, "target_verify_serial_rows") for row in rows)
    target_verify_graph_rows = sum(cycle_int_sum(row, "target_verify_graph_rows") for row in rows)
    target_verify_block_passes = sum(cycle_int_sum(row, "target_verify_block_passes") for row in rows)
    target_verify_block_rows = sum(cycle_int_sum(row, "target_verify_block_rows") for row in rows)
    target_verify_replay_rows = sum(cycle_int_sum(row, "target_verify_replay_rows") for row in rows)
    target_verify_direct_commit_rows = sum(cycle_int_sum(row, "target_verify_direct_commit_rows") for row in rows)
    target_verify_discarded_rows = sum(cycle_int_sum(row, "target_verify_discarded_rows") for row in rows)
    cycle_histograms = combine_cycle_histograms(rows)
    cycle_wall_count, cycle_wall_total_ms, stage_timing_totals_ms = combine_stage_timing_sums(rows)
    cycle_count = sum(len(row.get("cycles", [])) for row in rows)
    decode_tps = 1000.0 * total_output / total_cycle_ms if total_cycle_ms > 0 else 0.0
    ar_tps = 1000.0 * total_output / total_ar_ms if total_ar_ms > 0 else 0.0
    result = {
        "prompts": len(rows),
        "total_output_tokens": total_output,
        "total_accepted": total_accepted,
        "total_drafts": total_drafts,
        "decode_ms": total_cycle_ms,
        "decode_tok_s_weighted": decode_tps,
        "ar_baseline_tok_s_weighted_for_this_budget": ar_tps,
        "mtp_vs_ar_decode_ratio": decode_tps / off_tps if off_tps else (decode_tps / ar_tps if ar_tps else None),
        "draft_acceptance": total_accepted / total_drafts if total_drafts else 0.0,
        "accepted_per_output": total_accepted / total_output if total_output else None,
        "avg_output_tokens_per_prompt": total_output / len(rows) if rows else 0.0,
        "target_verify_layer_passes": target_verify_layer_passes,
        "target_verify_rows_evaluated": target_verify_rows_evaluated,
        "target_verify_serial_rows": target_verify_serial_rows,
        "target_verify_graph_rows": target_verify_graph_rows,
        "target_verify_block_passes": target_verify_block_passes,
        "target_verify_block_rows": target_verify_block_rows,
        "target_verify_replay_rows": target_verify_replay_rows,
        "target_verify_direct_commit_rows": target_verify_direct_commit_rows,
        "target_verify_discarded_rows": target_verify_discarded_rows,
        "target_verify_layer_passes_per_output": (
            target_verify_layer_passes / total_output if total_output else None
        ),
        "target_verify_rows_per_output": (
            target_verify_rows_evaluated / total_output if total_output else None
        ),
        "target_verify_replay_rows_per_output": (
            target_verify_replay_rows / total_output if total_output else None
        ),
        "cycle_histograms": cycle_histograms,
    }
    if cycle_wall_count:
        cycle_wall_over_legacy_ms = cycle_wall_total_ms - total_cycle_ms if cycle_wall_count == cycle_count else None
        result.update(
            {
                "cycle_wall_ms_count": cycle_wall_count,
                "cycle_wall_ms_total": cycle_wall_total_ms,
                "cycle_wall_ms_per_output": cycle_wall_total_ms / total_output if total_output else None,
                "cycle_wall_over_legacy_ms_total": cycle_wall_over_legacy_ms,
                "cycle_wall_over_legacy_ms_per_output": (
                    cycle_wall_over_legacy_ms / total_output
                    if cycle_wall_over_legacy_ms is not None and total_output else None
                ),
            }
        )
    if stage_timing_totals_ms:
        result["stage_timing_totals_ms"] = stage_timing_totals_ms
        result["stage_timing_per_output_ms"] = {
            name: value / total_output for name, value in stage_timing_totals_ms.items()
        } if total_output else {}
        result["stage_timing_per_cycle_ms"] = {
            name: value / cycle_count for name, value in stage_timing_totals_ms.items()
        } if cycle_count else {}
    return result


def aggregate_off_from_b1(rows: list[dict[str, Any]], *, expected_cycles: int | None = None) -> dict[str, Any]:
    for row in rows:
        validate_metric_row(row, expected_cycles=expected_cycles)
    total_output = sum(int(row["metrics"]["total_output_tokens"]) for row in rows)
    total_ar_ms = sum(cycle_sum(row, "ar_decode_ms") for row in rows)
    target_verify_layer_passes = sum(cycle_int_sum(row, "target_verify_layer_passes") for row in rows)
    target_verify_rows_evaluated = sum(cycle_int_sum(row, "target_verify_rows_evaluated") for row in rows)
    target_verify_serial_rows = sum(cycle_int_sum(row, "target_verify_serial_rows") for row in rows)
    target_verify_graph_rows = sum(cycle_int_sum(row, "target_verify_graph_rows") for row in rows)
    target_verify_block_passes = sum(cycle_int_sum(row, "target_verify_block_passes") for row in rows)
    target_verify_block_rows = sum(cycle_int_sum(row, "target_verify_block_rows") for row in rows)
    target_verify_replay_rows = sum(cycle_int_sum(row, "target_verify_replay_rows") for row in rows)
    target_verify_direct_commit_rows = sum(cycle_int_sum(row, "target_verify_direct_commit_rows") for row in rows)
    target_verify_discarded_rows = sum(cycle_int_sum(row, "target_verify_discarded_rows") for row in rows)
    cycle_histograms = combine_cycle_histograms(rows)
    return {
        "prompts": len(rows),
        "total_output_tokens": total_output,
        "decode_ms": total_ar_ms,
        "decode_tok_s_weighted": 1000.0 * total_output / total_ar_ms if total_ar_ms > 0 else 0.0,
        "target_verify_layer_passes": target_verify_layer_passes,
        "target_verify_rows_evaluated": target_verify_rows_evaluated,
        "target_verify_serial_rows": target_verify_serial_rows,
        "target_verify_graph_rows": target_verify_graph_rows,
        "target_verify_block_passes": target_verify_block_passes,
        "target_verify_block_rows": target_verify_block_rows,
        "target_verify_replay_rows": target_verify_replay_rows,
        "target_verify_direct_commit_rows": target_verify_direct_commit_rows,
        "target_verify_discarded_rows": target_verify_discarded_rows,
        "target_verify_layer_passes_per_output": (
            target_verify_layer_passes / total_output if total_output else None
        ),
        "target_verify_rows_per_output": (
            target_verify_rows_evaluated / total_output if total_output else None
        ),
        "target_verify_replay_rows_per_output": (
            target_verify_replay_rows / total_output if total_output else None
        ),
        "cycle_histograms": cycle_histograms,
        "source": "B1 native target-AR verifier time over the same prompt rows",
        "baseline_kind": "verifier_derived_from_b1_target_ar",
        "true_autoregressive_path": False,
    }


def validate_prompt_rows_for_summary(prompts: list[dict[str, Any]], *, label: str = "prompt suite") -> list[dict[str, Any]]:
    if not isinstance(prompts, list) or not prompts:
        raise BenchError(f"{label} requires non-empty prompt rows")
    seen_ids: set[str] = set()
    for index, row in enumerate(prompts):
        if not isinstance(row, dict):
            raise BenchError(f"{label} prompts[{index}] must be an object")
        prompt_id = row.get("id")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise BenchError(f"{label} prompts[{index}].id must be a non-empty string")
        if prompt_id in seen_ids:
            raise BenchError(f"{label} contains duplicate prompt id: {prompt_id}")
        seen_ids.add(prompt_id)
        category = row.get("category")
        if not isinstance(category, str) or not category.strip():
            raise BenchError(f"{label} prompt {prompt_id}.category must be a non-empty string")
        prompt_text = row.get("prompt")
        if not isinstance(prompt_text, str) or not prompt_text.strip():
            raise BenchError(f"{label} prompt {prompt_id}.prompt must be a non-empty string")
    return prompts


def raw_row_prompt_id(row: dict[str, Any], *, label: str) -> str:
    identities: list[tuple[str, str]] = []
    for field in ("suite_id", "prompt_id", "id"):
        value = row.get(field)
        if value is None or value == "":
            continue
        if not isinstance(value, str) or not value.strip():
            raise BenchError(f"{label} {field} must be a non-empty string")
        identities.append((field, value))
    if not identities:
        raise BenchError(f"{label} contains row without prompt id")
    prompt_id = identities[0][1]
    if any(value != prompt_id for _, value in identities[1:]):
        raise BenchError(f"{label} raw prompt identity fields must agree")
    return prompt_id


def raw_row_category(row: dict[str, Any], *, label: str, prompt_id: str) -> str:
    categories: list[tuple[str, str]] = []
    for field in ("suite_category", "category"):
        value = row.get(field)
        if value is None or value == "":
            continue
        if not isinstance(value, str) or not value.strip():
            raise BenchError(f"{label} {field} for {prompt_id} must be a non-empty string")
        categories.append((field, value))
    if not categories:
        raise BenchError(f"{label} category for {prompt_id} must be a non-empty string")
    category = categories[0][1]
    if any(value != category for _, value in categories[1:]):
        raise BenchError(f"{label} raw category identity fields must agree for {prompt_id}")
    return category


def row_prompt_id(row: dict[str, Any]) -> str:
    for field in ("suite_id", "prompt_id", "id"):
        value = row.get(field)
        if isinstance(value, str) and value:
            return value
    return ""


def row_category(row: dict[str, Any]) -> str:
    value = row.get("suite_category")
    if value is None or value == "":
        value = row.get("category")
    return value if isinstance(value, str) else ""


def validate_raw_budget_map(raw: Any) -> dict[int, list[dict[str, Any]]]:
    if not isinstance(raw, dict) or not raw:
        raise BenchError("category summary requires at least one MTP budget")
    out: dict[int, list[dict[str, Any]]] = {}
    for budget, rows in raw.items():
        if type(budget) is not int or budget <= 0:
            raise BenchError(f"raw MTP budget keys must be positive integers, got {budget!r}")
        if not isinstance(rows, list):
            raise BenchError(f"budget b{budget} rows must be a list")
        out[budget] = rows
    return dict(sorted(out.items()))


def validate_raw_prompt_coverage(*, prompts: list[dict[str, Any]], raw: dict[int, list[dict[str, Any]]]) -> None:
    prompts = validate_prompt_rows_for_summary(prompts)
    expected_ids = [row["id"] for row in prompts]
    expected_set = set(expected_ids)
    expected_category = {row["id"]: row["category"] for row in prompts}
    raw = validate_raw_budget_map(raw)
    for budget, rows in raw.items():
        seen: dict[str, int] = {}
        for row_index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise BenchError(f"budget b{budget} rows[{row_index}] must be an object")
            row_label = f"budget b{budget} rows[{row_index}]"
            prompt_id = raw_row_prompt_id(row, label=row_label)
            seen[prompt_id] = seen.get(prompt_id, 0) + 1
            if prompt_id not in expected_set:
                raise BenchError(f"budget b{budget} contains unexpected prompt id: {prompt_id}")
            category = raw_row_category(row, label=row_label, prompt_id=prompt_id)
            if category != expected_category[prompt_id]:
                raise BenchError(
                    f"budget b{budget} category mismatch for {prompt_id}: {category!r} != {expected_category[prompt_id]!r}"
                )
        duplicates = sorted(prompt_id for prompt_id, count in seen.items() if count > 1)
        if duplicates:
            raise BenchError(f"budget b{budget} contains duplicate prompt rows: {duplicates}")
        missing = [prompt_id for prompt_id in expected_ids if prompt_id not in seen]
        if missing:
            raise BenchError(f"budget b{budget} missing prompt rows: {missing}")


def build_split_contract(prompts: list[dict[str, Any]]) -> dict[str, Any]:
    prompts = validate_prompt_rows_for_summary(prompts)
    prompt_ids = [row["id"] for row in prompts]
    categories = sorted({row["category"] for row in prompts})
    heldout_ids = [prompt_id for prompt_id in prompt_ids if prompt_id in DEFAULT_HELDOUT_PROMPT_IDS]
    train_ids = [prompt_id for prompt_id in prompt_ids if prompt_id not in DEFAULT_HELDOUT_PROMPT_IDS]
    prompt_by_id = {row["id"]: row for row in prompts}
    heldout_categories = sorted({prompt_by_id[prompt_id]["category"] for prompt_id in heldout_ids})
    missing_default_heldouts = sorted(DEFAULT_HELDOUT_PROMPT_IDS.difference(prompt_ids))
    missing_default_full_ids = [prompt_id for prompt_id in DEFAULT_FULL_PROMPT_IDS if prompt_id not in prompt_ids]
    extra_vs_default_full_ids = [prompt_id for prompt_id in prompt_ids if prompt_id not in DEFAULT_FULL_PROMPT_IDS]
    return {
        "strategy": "fixed_category_heldout_v1",
        "purpose": "Detect train-only acceptance/speed gains before resuming MTP optimization.",
        "default_full_ids": list(DEFAULT_FULL_PROMPT_IDS),
        "default_heldout_ids": sorted(DEFAULT_HELDOUT_PROMPT_IDS),
        "train_ids": train_ids,
        "heldout_ids": heldout_ids,
        "full_ids": prompt_ids,
        "categories": categories,
        "heldout_categories": heldout_categories,
        "heldout_has_all_present_categories": set(heldout_categories) == set(categories),
        "full_suite_matches_default": tuple(prompt_ids) == DEFAULT_FULL_PROMPT_IDS,
        "missing_default_heldout_ids": missing_default_heldouts,
        "missing_default_full_ids": missing_default_full_ids,
        "extra_vs_default_full_ids": extra_vs_default_full_ids,
        "required_for_keep_decisions": True,
        "regression_rule": "Train improvements are not wins if heldout or full-suite acceptance/true-AR speed ratio regresses.",
    }


def filter_rows_by_prompt_ids(rows: list[dict[str, Any]], prompt_ids: set[str]) -> list[dict[str, Any]]:
    return [row for row in rows if row_prompt_id(row) in prompt_ids]


def aggregate_split(raw: dict[int, list[dict[str, Any]]], prompt_ids: list[str], *, expected_cycles: int | None = None) -> dict[str, Any]:
    prompt_id_set = set(prompt_ids)
    b1_rows = filter_rows_by_prompt_ids(raw[min(raw)], prompt_id_set)
    off = aggregate_off_from_b1(b1_rows, expected_cycles=expected_cycles)
    metrics: dict[str, Any] = {"off": {"label": "off", "budget": 0, **off, "mtp_vs_ar_decode_ratio": 1.0}}
    for budget, rows in sorted(raw.items()):
        split_rows = filter_rows_by_prompt_ids(rows, prompt_id_set)
        metrics[f"b{budget}"] = {
            "label": f"b{budget}",
            "budget": budget,
            **aggregate_rows(split_rows, off_tps=off["decode_tok_s_weighted"], expected_cycles=expected_cycles),
        }
    return {
        "prompt_ids": prompt_ids,
        "metrics": metrics,
    }


def build_split_summaries(prompts: list[dict[str, Any]], raw: dict[int, list[dict[str, Any]]], *, expected_cycles: int | None = None) -> dict[str, Any]:
    contract = build_split_contract(prompts)
    return {
        "contract": contract,
        "full": aggregate_split(raw, contract["full_ids"], expected_cycles=expected_cycles),
        "train": aggregate_split(raw, contract["train_ids"], expected_cycles=expected_cycles),
        "heldout": aggregate_split(raw, contract["heldout_ids"], expected_cycles=expected_cycles),
    }


def true_ar_artifact_from_path(path: Path) -> dict[str, Any]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(artifact, dict):
        raise BenchError("true AR baseline artifact must be a JSON object")
    validate_true_ar_artifact_schema(artifact, label="true AR baseline artifact")
    if artifact.get("true_autoregressive_path") is not True:
        raise BenchError("true AR baseline artifact must set true_autoregressive_path=true")
    if artifact.get("same_prompt_suite") is not True:
        raise BenchError("true AR baseline artifact must set same_prompt_suite=true")
    if artifact.get("same_timing_protocol") is not True:
        raise BenchError("true AR baseline artifact must set same_timing_protocol=true")
    validate_repo_provenance(artifact, label="true AR baseline artifact")
    rows = artifact.get("prompt_metrics")
    if not isinstance(rows, list) or not rows:
        raise BenchError("true AR baseline artifact must contain non-empty prompt_metrics[]")
    return artifact


def true_ar_rows_from_artifact(path: Path) -> list[dict[str, Any]]:
    return true_ar_artifact_from_path(path)["prompt_metrics"]


def validate_true_ar_prompt_rows(*, artifact: dict[str, Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    prompts = validate_prompt_rows_for_summary(prompts, label="true AR selected prompt suite")
    prompt_by_id = {row["id"]: row for row in prompts}
    expected_hashes = {prompt_id: prompt_sha256(row["prompt"]) for prompt_id, row in prompt_by_id.items()}
    prompt_hashes = artifact.get("prompt_hashes")
    if not isinstance(prompt_hashes, dict):
        raise BenchError("true AR baseline artifact requires prompt_hashes metadata")
    normalized_hashes: dict[str, str] = {}
    for prompt_id, value in prompt_hashes.items():
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise BenchError("true AR prompt_hashes keys must be non-empty strings")
        normalized_hashes[prompt_id] = validate_sha256_hex(value, label=f"true AR prompt_hashes.{prompt_id}")
    if normalized_hashes != expected_hashes:
        missing = sorted(set(expected_hashes) - set(normalized_hashes))
        extra = sorted(set(normalized_hashes) - set(expected_hashes))
        mismatched = sorted(
            prompt_id
            for prompt_id in set(expected_hashes).intersection(normalized_hashes)
            if normalized_hashes[prompt_id] != expected_hashes[prompt_id]
        )
        raise BenchError(
            "true AR prompt_hashes must exactly match selected prompt text; "
            f"missing={missing}, extra={extra}, mismatched={mismatched}"
        )

    expected_decode_tokens = require_positive_int(
        artifact.get("decode_tokens"),
        message="true AR baseline artifact protocol metadata requires positive decode_tokens",
    )
    expected_warmup_decode_tokens = require_nonnegative_int(
        artifact.get("warmup_decode_tokens"),
        message="true AR baseline artifact protocol metadata requires non-negative warmup_decode_tokens",
    )
    rows = artifact.get("prompt_metrics")
    if not isinstance(rows, list) or not rows:
        raise BenchError("true AR baseline artifact must contain non-empty prompt_metrics[]")
    seen: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise BenchError(f"true AR prompt_metrics[{index}] must be an object")
        prompt_id = ""
        for field in ("id", "prompt_id"):
            value = row.get(field)
            if value is None or value == "":
                continue
            if not isinstance(value, str) or not value.strip():
                raise BenchError(f"true AR prompt_metrics[{index}].{field} must be a non-empty string")
            prompt_id = value
            break
        if not prompt_id:
            raise BenchError("true AR prompt_metrics row missing id")
        if prompt_id in seen:
            raise BenchError(f"duplicate true AR prompt_metrics id: {prompt_id}")
        if prompt_id not in prompt_by_id:
            raise BenchError(f"true AR prompt id not in selected prompt suite: {prompt_id}")
        category = row.get("category")
        expected_category = prompt_by_id[prompt_id]["category"]
        if not isinstance(category, str) or not category.strip():
            raise BenchError(f"true AR prompt_metrics row category for {prompt_id} must be a non-empty string")
        if category != expected_category:
            raise BenchError(f"true AR category mismatch for {prompt_id}: {category!r} != {expected_category!r}")
        row_hash = row.get("prompt_sha256")
        if row_hash is None:
            raise BenchError(f"true AR prompt_metrics row requires prompt_sha256 for {prompt_id}")
        row_hash = validate_sha256_hex(row_hash, label=f"true AR prompt_metrics row {prompt_id}")
        if row_hash != expected_hashes[prompt_id]:
            raise BenchError(f"true AR prompt hash mismatch for {prompt_id}: {row_hash!r} != {expected_hashes[prompt_id]!r}")
        if row.get("finite_final_logits") is not True:
            raise BenchError(f"true AR prompt_metrics row requires finite_final_logits=true for {prompt_id}")
        output_tokens = require_positive_int(
            row.get("output_tokens"),
            message=f"true AR row for {prompt_id} must have positive output_tokens",
        )
        if output_tokens != expected_decode_tokens:
            raise BenchError(f"true AR row for {prompt_id} output_tokens must match artifact decode_tokens")
        warmup_decode_tokens = require_nonnegative_int(
            row.get("warmup_decode_tokens"),
            message=f"true AR row for {prompt_id} warmup_decode_tokens must match artifact warmup_decode_tokens",
        )
        if warmup_decode_tokens != expected_warmup_decode_tokens:
            raise BenchError(f"true AR row for {prompt_id} warmup_decode_tokens must match artifact warmup_decode_tokens")
        decode_ms = finite_float(row.get("decode_ms"), prompt_id=prompt_id, field="true_ar.prompt_metrics[].decode_ms")
        if decode_ms <= 0.0:
            raise BenchError(f"true AR row for {prompt_id} must have positive decode_ms")
        seen[prompt_id] = {"id": prompt_id, "category": category, "output_tokens": output_tokens, "decode_ms": decode_ms}
    expected_ids = set(prompt_by_id)
    seen_ids = set(seen)
    if seen_ids != expected_ids:
        missing = sorted(expected_ids - seen_ids)
        extra = sorted(seen_ids - expected_ids)
        raise BenchError(f"true AR prompt_metrics must exactly match selected prompts; missing={missing}, extra={extra}")
    return seen


def aggregate_true_ar_rows(rows_by_id: dict[str, dict[str, Any]], prompt_ids: list[str]) -> dict[str, Any]:
    rows = [rows_by_id[prompt_id] for prompt_id in prompt_ids]
    output_tokens = sum(int(row["output_tokens"]) for row in rows)
    decode_ms = sum(float(row["decode_ms"]) for row in rows)
    return {
        "prompts": len(rows),
        "total_output_tokens": output_tokens,
        "decode_ms": decode_ms,
        "decode_tok_s_weighted": 1000.0 * output_tokens / decode_ms if decode_ms > 0 else 0.0,
    }


def attach_true_ar_baseline(summary: dict[str, Any], *, rows_by_id: dict[str, dict[str, Any]], source: Path, artifact_schema: dict[str, Any], repo: dict[str, Any], commands: list[str], protocol: dict[str, Any]) -> dict[str, Any]:
    prompt_ids = [str(row["id"]) for row in summary["prompts"]]
    full_metric = aggregate_true_ar_rows(rows_by_id, prompt_ids)
    category_metrics = {
        category: aggregate_true_ar_rows(rows_by_id, [row["id"] for row in summary["prompts"] if row["category"] == category])
        for category in sorted(summary["categories"])
    }
    split_metrics = {
        split_name: aggregate_true_ar_rows(rows_by_id, payload["prompt_ids"])
        for split_name, payload in summary["splits"].items()
        if split_name != "contract"
    }

    summary["true_ar_baseline"] = {
        "available": True,
        "true_autoregressive_path": True,
        "same_prompt_suite": True,
        "same_timing_protocol": True,
        "source": str(source),
        "artifact_schema": artifact_schema["schema"],
        "artifact_kind": artifact_schema["kind"],
        "repo": repo,
        "commands": commands,
        "protocol": {key: value for key, value in protocol.items() if key != "timing_protocol"},
        "timing_protocol": protocol["timing_protocol"],
        "prompt_count": len(prompt_ids),
        "totals": full_metric,
        "categories": category_metrics,
        "splits": split_metrics,
    }
    summary["true_ar_comparison_available"] = True
    summary["speed_claim_eligible"] = False
    summary["promotion_blocker"] = (
        "true_ar_baseline is attached and mtp_vs_true_ar_decode_ratio is available, "
        "but this diagnostic category artifact is not a retained speed claim. "
        "Promotion still requires the retained benchmark protocol: full validation shape, "
        "hermetic/warm timing, and benchmark rollup evidence."
    )
    summary["diagnostic_notes"].append(
        "A true no-MTP AR baseline artifact was attached; mtp_vs_true_ar_decode_ratio is available for same-protocol diagnostics, but speed_claim_eligible remains false until the retained benchmark protocol is satisfied."
    )

    true_ar_tps = full_metric["decode_tok_s_weighted"]
    for label, row in summary["totals"].items():
        row["true_ar_decode_tok_s_weighted"] = true_ar_tps
        if label != "off":
            row["mtp_vs_true_ar_decode_ratio"] = row["decode_tok_s_weighted"] / true_ar_tps if true_ar_tps else None

    for category, payload in summary["categories"].items():
        category_tps = category_metrics[category]["decode_tok_s_weighted"]
        for label, row in payload.items():
            row["true_ar_decode_tok_s_weighted"] = category_tps
            if label != "off":
                row["mtp_vs_true_ar_decode_ratio"] = row["decode_tok_s_weighted"] / category_tps if category_tps else None

    for split_name, payload in summary["splits"].items():
        if split_name == "contract":
            continue
        split_tps = split_metrics[split_name]["decode_tok_s_weighted"]
        for label, row in payload["metrics"].items():
            row["true_ar_decode_tok_s_weighted"] = split_tps
            if label != "off":
                row["mtp_vs_true_ar_decode_ratio"] = row["decode_tok_s_weighted"] / split_tps if split_tps else None

    return validate_speed_claim_contract(populate_objective_metrics(summary))


def validate_speed_claim_contract(summary: dict[str, Any]) -> dict[str, Any]:
    """Ensure speed-promotable artifacts contain a real AR baseline.

    Verifier-derived ``off`` rows are useful economics telemetry, but they are
    not an independently measured no-MTP autoregressive path. Keep this as a
    machine-checkable invariant so future harness edits cannot accidentally flip
    ``speed_claim_eligible`` back on without adding the true baseline evidence.
    """
    claim_flags = validate_claim_flags(summary, label="speed-claim summary")
    if not claim_flags["speed_claim_eligible"]:
        return summary
    validate_category_summary_schema(summary, label="speed-claim summary")
    validate_repo_provenance(summary, label="speed-claim summary")
    validate_command_provenance(summary, label="speed-claim summary")
    validate_summary_prompt_metadata(summary, label="speed-claim summary")
    true_ar = summary.get("true_ar_baseline")
    if not isinstance(true_ar, dict):
        raise BenchError("speed_claim_eligible=true requires true_ar_baseline metadata")
    if true_ar.get("true_autoregressive_path") is not True:
        raise BenchError("speed_claim_eligible=true requires a true no-MTP autoregressive baseline")
    if true_ar.get("same_prompt_suite") is not True:
        raise BenchError("speed_claim_eligible=true requires true AR measured on the same prompt suite")
    if true_ar.get("same_timing_protocol") is not True:
        raise BenchError("speed_claim_eligible=true requires true AR measured with the same timing protocol")
    validate_attached_true_ar_artifact_schema(true_ar, label="speed-claim true_ar_baseline")
    validate_attached_true_ar_source(true_ar, label="speed-claim true_ar_baseline")
    validate_repo_provenance(true_ar, label="speed-claim true_ar_baseline")
    validate_command_provenance(true_ar, label="speed-claim true_ar_baseline")
    validate_attached_true_ar_protocol(true_ar, label="speed-claim true_ar_baseline")
    validate_attached_true_ar_timing_protocol(true_ar, label="speed-claim true_ar_baseline")
    budget_labels = summary_mtp_budget_labels(summary, label="speed_claim_eligible=true")
    if not budget_labels:
        raise BenchError("speed_claim_eligible=true requires at least one guarded MTP objective budget")
    for budget_label in budget_labels:
        try:
            objective_metrics_for_budget(summary, budget_label)
        except BenchError as exc:
            raise BenchError(f"speed_claim_eligible=true requires guarded objective metrics for {budget_label}: {exc}") from exc
    return summary


def objective_metrics_for_budget(summary: dict[str, Any], budget_label: str | int) -> dict[str, Any]:
    """Extract honest optimization metrics for one MTP budget.

    Future optimization loops should consume this compact view instead of ad-hoc
    JSON paths. It deliberately requires true-AR comparison metadata and heldout
    coverage, so verifier-derived ``off`` / ``B0`` rows cannot become the speed
    denominator by accident.
    """
    label = canonical_mtp_budget_label(budget_label)
    summary_artifact = validate_category_summary_schema(summary, label="objective summary")
    claim_flags = validate_claim_flags(summary, label="objective summary")
    summary_repo = validate_repo_provenance(summary, label="objective summary")
    summary_prompts = validate_summary_prompt_metadata(summary, label="objective summary")
    if summary.get("true_ar_comparison_available") is not True:
        raise BenchError("objective metrics require true_ar_comparison_available=true")
    true_ar = summary.get("true_ar_baseline")
    if not isinstance(true_ar, dict) or true_ar.get("available") is not True:
        raise BenchError("objective metrics require an attached true_ar_baseline")
    validate_attached_true_ar_baseline_flags(true_ar)
    true_ar_artifact = validate_attached_true_ar_artifact_schema(true_ar, label="attached true_ar_baseline")
    true_ar_source = validate_attached_true_ar_source(true_ar, label="attached true_ar_baseline")
    true_ar_repo = validate_repo_provenance(true_ar, label="attached true_ar_baseline")
    validate_attached_true_ar_repo_matches_summary(summary_repo, true_ar_repo)
    summary_commands = validate_command_provenance(summary, label="objective summary")
    true_ar_commands = validate_command_provenance(true_ar, label="attached true_ar_baseline")
    true_ar_protocol = validate_attached_true_ar_protocol(true_ar, label="attached true_ar_baseline")
    true_ar_timing_protocol = validate_attached_true_ar_timing_protocol(true_ar, label="attached true_ar_baseline")
    validate_attached_true_ar_protocol_matches_summary(
        summary,
        summary_prompts=summary_prompts,
        true_ar_protocol=true_ar_protocol,
    )
    summary_categories, category_metrics = validate_summary_category_budget_metrics(
        summary,
        label="objective summary",
        budget_label=label,
        category_counts=summary_prompts["category_counts"],
        true_ar=true_ar,
    )
    true_ar_totals = validate_true_ar_totals_consistency(true_ar, expected_decode_tokens=true_ar_protocol["decode_tokens"])
    splits = summary.get("splits")
    if not isinstance(splits, dict):
        raise BenchError("objective metrics require splits")
    contract = splits.get("contract")
    if not isinstance(contract, dict) or contract.get("heldout_has_all_present_categories") is not True:
        raise BenchError("objective metrics require heldout coverage for all present categories")
    if contract.get("full_suite_matches_default") is not True:
        raise BenchError("objective metrics require the full default mtp-bench category prompt suite")
    expected_full_ids = list(DEFAULT_FULL_PROMPT_IDS)
    actual_full_ids = validate_prompt_id_list(contract.get("full_ids"), label="splits.contract.full_ids")
    if actual_full_ids != expected_full_ids:
        raise BenchError("objective metrics require splits.contract.full_ids to match the default full prompt order")
    expected_heldout_ids = [prompt_id for prompt_id in expected_full_ids if prompt_id in DEFAULT_HELDOUT_PROMPT_IDS]
    actual_heldout_ids = validate_prompt_id_list(contract.get("heldout_ids"), label="splits.contract.heldout_ids")
    if actual_heldout_ids != expected_heldout_ids:
        raise BenchError("objective metrics require the fixed default heldout prompt IDs")
    expected_train_ids = [prompt_id for prompt_id in expected_full_ids if prompt_id not in DEFAULT_HELDOUT_PROMPT_IDS]
    actual_train_ids = validate_prompt_id_list(contract.get("train_ids"), label="splits.contract.train_ids")
    if actual_train_ids != expected_train_ids:
        raise BenchError("objective metrics require train prompt IDs to be the default full-minus-heldout complement")
    validate_default_prompt_fixture_metadata(summary_prompts)

    out: dict[str, Any] = {
        "budget": label,
        "true_ar_comparison_available": True,
        "speed_claim_eligible": claim_flags["speed_claim_eligible"],
        "performance_claim": claim_flags["performance_claim"],
        "summary_artifact": summary_artifact,
        "true_ar_artifact": true_ar_artifact,
        "true_ar_source": true_ar_source,
        "summary_repo": validate_repo_provenance(summary, label="objective summary"),
        "true_ar_repo": validate_repo_provenance(true_ar, label="attached true_ar_baseline"),
        "summary_prompts": summary_prompts,
        "summary_categories": summary_categories,
        "category_metrics": category_metrics,
        "true_ar_totals": true_ar_totals,
        "summary_commands": summary_commands,
        "true_ar_commands": true_ar_commands,
        "true_ar_protocol": true_ar_protocol,
        "true_ar_timing_protocol": true_ar_timing_protocol,
        "heldout_ids": actual_heldout_ids,
        "train_ids": actual_train_ids,
    }
    true_ar_splits = true_ar.get("splits")
    if not isinstance(true_ar_splits, dict):
        raise BenchError("objective metrics require attached true_ar_baseline.splits")
    full_budget_row: dict[str, Any] | None = None
    mtp_split_rows: dict[str, dict[str, Any]] = {}
    true_ar_split_rows: dict[str, dict[str, Any]] = {}
    split_contract_keys = {"full": "full_ids", "train": "train_ids", "heldout": "heldout_ids"}
    for split_name in ("full", "train", "heldout"):
        split = splits.get(split_name)
        if not isinstance(split, dict):
            raise BenchError(f"objective metrics require splits.{split_name}")
        contract_key = split_contract_keys[split_name]
        expected_split_ids = validate_prompt_id_list(contract.get(contract_key), label=f"splits.contract.{contract_key}")
        split_prompt_ids = validate_prompt_id_list(split.get("prompt_ids"), label=f"splits.{split_name}.prompt_ids")
        if split_prompt_ids != expected_split_ids:
            raise BenchError(f"objective metrics require splits.{split_name}.prompt_ids to match splits.contract.{contract_key}")
        split_prompt_count = len(split_prompt_ids)
        metrics = split.get("metrics")
        if not isinstance(metrics, dict) or label not in metrics:
            raise BenchError(f"objective metrics missing {label} for split {split_name}")
        row = metrics[label]
        if split_name == "full":
            full_budget_row = row
        required = (
            "accepted_per_output",
            "draft_acceptance",
            "decode_ms",
            "decode_tok_s_weighted",
            "mtp_vs_true_ar_decode_ratio",
            "prompts",
            "total_output_tokens",
            "total_accepted",
            "total_drafts",
        )
        missing = [field for field in required if field not in row or row[field] is None]
        if missing:
            raise BenchError(f"objective metrics missing {missing} for {split_name}.{label}")
        prompts_count = metric_int(row["prompts"], label=f"{split_name}.{label}.prompts")
        if prompts_count != split_prompt_count:
            raise BenchError(f"objective metrics require {split_name}.{label}.prompts to match splits.{split_name}.prompt_ids length")
        output = metric_int(row.get("total_output_tokens"), label=f"{split_name}.{label}.total_output_tokens")
        accepted = metric_nonnegative_int(row.get("total_accepted"), label=f"{split_name}.{label}.total_accepted")
        drafts = metric_nonnegative_int(row.get("total_drafts"), label=f"{split_name}.{label}.total_drafts")
        if accepted > output:
            raise BenchError(f"objective metrics require {split_name}.{label}.total_accepted <= total_output_tokens")
        if accepted > drafts:
            raise BenchError(f"objective metrics require {split_name}.{label}.total_accepted <= total_drafts")
        accepted_per_output = finite_unit_interval_objective(row["accepted_per_output"], label=f"{split_name}.{label}.accepted_per_output")
        draft_acceptance = finite_unit_interval_objective(row["draft_acceptance"], label=f"{split_name}.{label}.draft_acceptance")
        if not math.isclose(accepted_per_output, accepted / output, rel_tol=1e-9, abs_tol=1e-12):
            raise BenchError(f"objective metrics require {split_name}.{label}.accepted_per_output to match split counts")
        expected_draft_acceptance = accepted / drafts if drafts else 0.0
        if not math.isclose(draft_acceptance, expected_draft_acceptance, rel_tol=1e-9, abs_tol=1e-12):
            raise BenchError(f"objective metrics require {split_name}.{label}.draft_acceptance to match split counts")
        true_ar_split = true_ar_splits.get(split_name)
        if not isinstance(true_ar_split, dict):
            raise BenchError(f"objective metrics require attached true_ar_baseline.splits.{split_name}")
        true_ar_prompts_count = metric_int(
            true_ar_split.get("prompts"),
            label=f"attached true_ar_baseline.splits.{split_name}.prompts",
        )
        if true_ar_prompts_count != split_prompt_count:
            raise BenchError(f"objective metrics require attached true_ar_baseline.splits.{split_name}.prompts to match splits.{split_name}.prompt_ids length")
        if true_ar_prompts_count != prompts_count:
            raise BenchError(
                f"objective metrics require {split_name}.{label}.prompts to match attached true_ar_baseline.splits.{split_name}.prompts"
            )
        true_ar_split_row = validate_true_ar_aggregate_row(
            true_ar_split,
            label=f"attached true_ar_baseline.splits.{split_name}",
            expected_decode_tokens=true_ar_protocol["decode_tokens"],
        )
        decode_tok_s = finite_nonnegative_objective(row["decode_tok_s_weighted"], label=f"{split_name}.{label}.decode_tok_s_weighted")
        decode_ms = validate_decode_tps_from_ms(
            output=output,
            decode_ms_value=row["decode_ms"],
            decode_tok_s=decode_tok_s,
            label=f"{split_name}.{label}",
        )
        ratio = finite_nonnegative_objective(row["mtp_vs_true_ar_decode_ratio"], label=f"{split_name}.{label}.mtp_vs_true_ar_decode_ratio")
        true_ar_tok_s = true_ar_split_row["decode_tok_s_weighted"]
        expected_ratio = decode_tok_s / true_ar_tok_s
        if not math.isclose(ratio, expected_ratio, rel_tol=1e-9, abs_tol=1e-12):
            raise BenchError(
                f"objective metrics require {split_name}.{label}.mtp_vs_true_ar_decode_ratio to match attached true_ar_baseline.splits.{split_name}"
            )
        mtp_split_rows[split_name] = {
            "prompts": prompts_count,
            "total_output_tokens": output,
            "total_accepted": accepted,
            "total_drafts": drafts,
            "decode_ms": decode_ms,
        }
        true_ar_split_rows[split_name] = true_ar_split_row
        out[split_name] = {
            "accepted_per_output": accepted_per_output,
            "draft_acceptance": draft_acceptance,
            "decode_tok_s_weighted": decode_tok_s,
            "mtp_vs_true_ar_decode_ratio": ratio,
            "prompts": prompts_count,
            "decode_ms": decode_ms,
        }
    validate_split_partition_sums(
        mtp_split_rows,
        label=f"MTP splits.{label}",
        count_fields=("prompts", "total_output_tokens", "total_accepted", "total_drafts"),
    )
    validate_split_partition_sums(
        true_ar_split_rows,
        label="attached true_ar_baseline.splits",
        count_fields=("prompts", "total_output_tokens"),
    )
    if full_budget_row is None:
        raise BenchError(f"objective metrics missing {label} for split full")
    out["summary_totals"] = validate_summary_budget_totals_consistency(
        summary,
        budget_label=label,
        full_row=full_budget_row,
        true_ar_totals=true_ar_totals,
    )
    return out


def summary_protocol_signature(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": summary.get("schema"),
        "kind": summary.get("kind"),
        "model": summary.get("model"),
        "quant": summary.get("quant"),
        "prompt_file": summary.get("prompt_file"),
        "cycles": summary.get("cycles"),
        "prompts": summary.get("prompts"),
        "default_full_ids": (summary.get("splits") or {}).get("contract", {}).get("default_full_ids"),
        "heldout_ids": (summary.get("splits") or {}).get("contract", {}).get("heldout_ids"),
        "train_ids": (summary.get("splits") or {}).get("contract", {}).get("train_ids"),
    }


def true_ar_baseline_signature(summary: dict[str, Any]) -> dict[str, Any]:
    true_ar = summary.get("true_ar_baseline")
    if not isinstance(true_ar, dict) or true_ar.get("available") is not True:
        raise BenchError("objective comparison requires attached true_ar_baseline metadata")
    return {
        "source": validate_attached_true_ar_source(true_ar, label="attached true_ar_baseline"),
        "artifact": validate_attached_true_ar_artifact_schema(true_ar, label="attached true_ar_baseline"),
        "repo": validate_repo_provenance(true_ar, label="attached true_ar_baseline"),
        "commands": validate_command_provenance(true_ar, label="attached true_ar_baseline"),
        "protocol": validate_attached_true_ar_protocol(true_ar, label="attached true_ar_baseline"),
        "timing_protocol": validate_attached_true_ar_timing_protocol(true_ar, label="attached true_ar_baseline"),
        "prompt_count": true_ar.get("prompt_count"),
        "totals": true_ar.get("totals"),
        "categories": true_ar.get("categories"),
        "splits": true_ar.get("splits"),
    }


def compare_objective_metrics(
    baseline_summary: dict[str, Any],
    candidate_summary: dict[str, Any],
    budget_label: str | int,
    *,
    tolerance: float = 0.0,
    tok_s_tolerance: float | None = None,
    ratio_tolerance: float | None = None,
    acceptance_tolerance: float | None = None,
    guard_acceptance: bool = False,
) -> dict[str, Any]:
    """Use absolute noise bounds in each metric's units. Acceptance is opt-in."""
    limits = {
        'decode_tok_s_weighted': tolerance if tok_s_tolerance is None else tok_s_tolerance,
        'mtp_vs_true_ar_decode_ratio': tolerance if ratio_tolerance is None else ratio_tolerance,
        'draft_acceptance': tolerance if acceptance_tolerance is None else acceptance_tolerance,
        'accepted_per_output': tolerance,
    }
    if any(not math.isfinite(limit) or limit < 0.0 for limit in limits.values()):
        raise BenchError("objective comparison tolerance must be finite and non-negative")
    baseline = objective_metrics_for_budget(baseline_summary, budget_label)
    candidate = objective_metrics_for_budget(candidate_summary, budget_label)
    if baseline["heldout_ids"] != candidate["heldout_ids"]:
        raise BenchError("objective comparison requires identical heldout_ids")
    if baseline["train_ids"] != candidate["train_ids"]:
        raise BenchError("objective comparison requires identical train_ids")
    baseline_protocol = summary_protocol_signature(baseline_summary)
    candidate_protocol = summary_protocol_signature(candidate_summary)
    if baseline_protocol != candidate_protocol:
        raise BenchError("objective comparison requires identical benchmark protocol metadata")
    baseline_true_ar = true_ar_baseline_signature(baseline_summary)
    candidate_true_ar = true_ar_baseline_signature(candidate_summary)
    if baseline_true_ar != candidate_true_ar:
        raise BenchError("objective comparison requires identical attached true_ar_baseline metadata")

    fields = ("accepted_per_output", "draft_acceptance", "decode_tok_s_weighted", "mtp_vs_true_ar_decode_ratio")
    deltas: dict[str, dict[str, float]] = {}
    for split_name in ("full", "train", "heldout"):
        deltas[split_name] = {
            field: float(candidate[split_name][field]) - float(baseline[split_name][field])
            for field in fields
        }
    baseline_categories = baseline.get("category_metrics")
    candidate_categories = candidate.get("category_metrics")
    if not isinstance(baseline_categories, dict) or not isinstance(candidate_categories, dict):
        raise BenchError("objective comparison requires category_metrics")
    if set(baseline_categories) != set(candidate_categories):
        raise BenchError("objective comparison requires identical category_metrics keys")
    category_deltas: dict[str, dict[str, float]] = {}
    for category in sorted(baseline_categories):
        category_deltas[category] = {
            field: float(candidate_categories[category][field]) - float(baseline_categories[category][field])
            for field in fields
        }

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    report_only_improvements: list[dict[str, Any]] = []
    report_only_regressions: list[dict[str, Any]] = []
    required_speed_improvement_fields = ("decode_tok_s_weighted", "mtp_vs_true_ar_decode_ratio")
    nonregression_fields = required_speed_improvement_fields + (('draft_acceptance',) if guard_acceptance else ())
    report_only_fields = tuple(field for field in fields if field not in nonregression_fields)
    gated_split_scopes = ("full", "heldout")
    gated_category_scopes = tuple(sorted(baseline_categories))
    for dimension, scopes, before, after, changes in (
        ('split', gated_split_scopes, baseline, candidate, deltas),
        ('category', gated_category_scopes, baseline_categories, candidate_categories, category_deltas),
    ):
        for scope in scopes:
            for field in fields:
                delta = changes[scope][field]
                if abs(delta) <= limits[field]:
                    continue
                if field in nonregression_fields:
                    target = improvements if delta > 0 else regressions
                else:
                    target = report_only_improvements if delta > 0 else report_only_regressions
                target.append({
                    dimension: scope, 'field': field, 'baseline': float(before[scope][field]),
                    'candidate': float(after[scope][field]), 'delta': delta,
                })

    required_speed_improvements: list[dict[str, Any]] = []
    missing_required_speed_improvements: list[dict[str, Any]] = []
    for field in required_speed_improvement_fields:
        delta = deltas["full"][field]
        payload = {
            "split": "full",
            "field": field,
            "baseline": float(baseline["full"][field]),
            "candidate": float(candidate["full"][field]),
            "delta": delta,
        }
        if delta > limits[field]:
            required_speed_improvements.append(payload)
        else:
            missing_required_speed_improvements.append(payload)
    draft_acceptance_delta = deltas["full"]["draft_acceptance"]
    draft_acceptance_improved = draft_acceptance_delta > limits['draft_acceptance']
    guarded_improved = not regressions and not missing_required_speed_improvements

    if regressions:
        decision_state = "fail_regressed"
    elif guarded_improved:
        decision_state = "pass_speed_improved"
    else:
        decision_state = "pass_no_speed_improvement"

    return {
        "budget": baseline["budget"],
        "passed": not regressions,
        "guarded_improved": guarded_improved,
        "draft_acceptance_improved": draft_acceptance_improved,
        "decision_state": decision_state,
        "nonregression_fields": list(nonregression_fields),
        "required_speed_improvement_fields": list(required_speed_improvement_fields),
        "report_only_fields": list(report_only_fields),
        "guarded_split_scopes": list(gated_split_scopes),
        "guarded_category_scopes": list(gated_category_scopes),
        "train_report_only": True,
        "regressions": regressions,
        "improvements": improvements,
        "report_only_improvements": report_only_improvements,
        'report_only_regressions': report_only_regressions,
        'tolerances': limits,
        "required_speed_improvements": required_speed_improvements,
        "missing_required_speed_improvements": missing_required_speed_improvements,
        "tolerance": tolerance,
        "benchmark_protocol": baseline_protocol,
        "true_ar_baseline": baseline_true_ar,
        "baseline": baseline,
        "candidate": candidate,
        "deltas": deltas,
        "category_deltas": category_deltas,
        "decision_rule": (
            "full-suite decode_tok_s_weighted and mtp_vs_true_ar_decode_ratio must improve for guarded_improved; "
            f"full/heldout/every-category {', '.join(nonregression_fields)} must not regress; "
            "accepted_per_output is report-only and cannot justify a keep by itself; train deltas are report-only"
        ),
    }


def compare_objective_metrics_for_budgets(
    baseline_summary: dict[str, Any],
    candidate_summary: dict[str, Any],
    budget_labels: list[str | int],
    *,
    tolerance: float = 0.0,
    tok_s_tolerance: float | None = None,
    ratio_tolerance: float | None = None,
    acceptance_tolerance: float | None = None,
    guard_acceptance: bool = False,
) -> dict[str, Any]:
    """Compare multiple MTP budgets with B1 as the primary keep metric.

    The GGUF-MTP optimize loop currently optimizes B1 tok/s, but B2/B3 should be
    visible and non-regressing while we iterate.  The first budget in
    ``budget_labels`` is the primary speed-improvement budget; every listed
    budget must pass the normal non-regression guard.
    """

    if not budget_labels:
        raise BenchError("objective comparison requires at least one MTP budget")
    labels: list[str] = []
    for budget_label in budget_labels:
        label = canonical_mtp_budget_label(budget_label)
        if label in labels:
            raise BenchError(f"objective comparison budgets must not contain duplicates: {label}")
        labels.append(label)

    per_budget = {
        label: compare_objective_metrics(
            baseline_summary, candidate_summary, label, tolerance=tolerance,
            tok_s_tolerance=tok_s_tolerance, ratio_tolerance=ratio_tolerance,
            acceptance_tolerance=acceptance_tolerance, guard_acceptance=guard_acceptance,
        )
        for label in labels
    }
    primary_label = labels[0]
    primary = per_budget[primary_label]
    passed = all(row["passed"] for row in per_budget.values())
    all_guarded_improved = all(row["guarded_improved"] for row in per_budget.values())
    guarded_improved = bool(passed and primary["guarded_improved"])
    draft_acceptance_improved = bool(passed and primary["draft_acceptance_improved"])

    if not passed:
        decision_state = "fail_regressed"
    elif guarded_improved:
        decision_state = "pass_primary_speed_improved"
    else:
        decision_state = "pass_no_primary_speed_improvement"

    return {
        "budgets": labels,
        "primary_budget": primary_label,
        "passed": passed,
        "guarded_improved": guarded_improved,
        "all_guarded_improved": all_guarded_improved,
        "draft_acceptance_improved": draft_acceptance_improved,
        "decision_state": decision_state,
        "tolerance": tolerance,
        "per_budget": per_budget,
        'tolerances': primary['tolerances'],
        "regressions": [
            {"budget": label, **regression}
            for label, row in per_budget.items()
            for regression in row["regressions"]
        ],
        "missing_required_speed_improvements": [
            {"budget": label, **missing}
            for label, row in per_budget.items()
            for missing in row["missing_required_speed_improvements"]
        ],
        "decision_rule": (
            f"primary budget {primary_label} must improve full-suite decode_tok_s_weighted and "
            "mtp_vs_true_ar_decode_ratio; every listed budget must pass full/heldout/category "
            f"non-regression guards for {', '.join(primary['nonregression_fields'])}; accepted_per_output is report-only"
        ),
    }


def populate_objective_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Populate top-level objective metrics when all guardrails are satisfied."""
    summary["objective_metrics_available"] = False
    summary["objective_metrics_blocker"] = None
    summary["objectives"] = {}
    try:
        labels = summary_mtp_budget_labels(summary, label="objective metrics")
    except BenchError as exc:
        summary["objective_metrics_blocker"] = str(exc)
        return summary
    for label in labels:
        try:
            summary["objectives"][label] = objective_metrics_for_budget(summary, label)
        except BenchError as exc:
            summary["objectives"] = {}
            summary["objective_metrics_blocker"] = str(exc)
            return summary
    summary["objective_metrics_available"] = bool(labels)
    if not labels:
        summary["objective_metrics_blocker"] = "no MTP budget rows available"
    return summary


def build_summary(*, args: argparse.Namespace, prompts: list[dict[str, Any]], raw: dict[int, list[dict[str, Any]]], commands: list[str]) -> dict[str, Any]:
    model_arg = build_summary_path_arg(getattr(args, "model", None), field="model")
    prompts_arg = build_summary_path_arg(getattr(args, "prompts", None), field="prompts")
    raw_root_arg = build_summary_path_arg(getattr(args, "raw_root", None), field="raw_root")
    cycles_arg = build_summary_cycles_arg(getattr(args, "cycles", None))
    max_output_tokens = int(getattr(args, "max_output_tokens", 0) or 0)
    expected_cycles = None if max_output_tokens > 0 else cycles_arg
    commands_arg = validate_command_list(commands, label="build summary", allow_empty=True)
    raw = validate_raw_budget_map(raw)
    validate_raw_prompt_coverage(prompts=prompts, raw=raw)
    b1_rows = raw[min(raw)]
    off_total = aggregate_off_from_b1(b1_rows, expected_cycles=expected_cycles)
    categories = sorted({row["category"] for row in prompts})
    prompt_meta = {row["id"]: row for row in prompts}

    totals: dict[str, Any] = {"off": {"label": "off", "budget": 0, **off_total, "mtp_vs_ar_decode_ratio": 1.0}}
    off_by_category: dict[str, dict[str, Any]] = {}
    for category in categories:
        b1_cat = [row for row in b1_rows if row["suite_category"] == category]
        off_by_category[category] = aggregate_off_from_b1(b1_cat, expected_cycles=expected_cycles)

    category_summary: dict[str, dict[str, Any]] = {
        category: {
            "off": {
                "label": "off",
                "budget": 0,
                **off_by_category[category],
                "mtp_vs_ar_decode_ratio": 1.0,
            }
        }
        for category in categories
    }

    for budget, rows in sorted(raw.items()):
        totals[f"b{budget}"] = {
            "label": f"b{budget}",
            "budget": budget,
            **aggregate_rows(rows, off_tps=off_total["decode_tok_s_weighted"], expected_cycles=expected_cycles),
        }
        for category in categories:
            cat_rows = [row for row in rows if row["suite_category"] == category]
            category_summary[category][f"b{budget}"] = {
                "label": f"b{budget}",
                "budget": budget,
                **aggregate_rows(cat_rows, off_tps=off_by_category[category]["decode_tok_s_weighted"], expected_cycles=expected_cycles),
            }

    best = {
        "total_by_decode_tok_s": max((v for k, v in totals.items() if k != "off"), key=lambda x: x["decode_tok_s_weighted"])["label"],
        "total_by_accepted_per_output": max((v for k, v in totals.items() if k != "off"), key=lambda x: x["accepted_per_output"])["label"],
        "categories_by_decode_tok_s": {},
        "categories_by_accepted_per_output": {},
    }
    for category, payload in category_summary.items():
        best["categories_by_decode_tok_s"][category] = max((v for k, v in payload.items() if k != "off"), key=lambda x: x["decode_tok_s_weighted"])["label"]
        best["categories_by_accepted_per_output"][category] = max((v for k, v in payload.items() if k != "off"), key=lambda x: x["accepted_per_output"])["label"]

    split_summaries = build_split_summaries(prompts, raw, expected_cycles=expected_cycles)

    true_ar_baseline_json = getattr(args, "true_ar_baseline_json", None)

    summary = {
        "schema": MTP_CATEGORY_SCHEMA,
        "kind": MTP_CATEGORY_KIND,
        "status": "diagnostic_retained",
        "performance_claim": False,
        "speed_claim_eligible": False,
        "true_ar_comparison_available": False,
        "objective_metrics_available": False,
        "objective_metrics_blocker": "true AR comparison is not attached",
        "objectives": {},
        "promotion_blocker": (
            "off/AR is derived from B1 target-verifier timing, not a true no-MTP "
            "autoregressive generation path. MTP speed promotion requires a separate "
            "true AR baseline measured by the benchmark script over the same prompt suite."
        ),
        "ar_baseline_contract": {
            "required_for_speed_claims": "true_no_mtp_autoregressive_generation",
            "current_off_kind": "verifier_derived_from_b1_target_ar",
            "current_off_true_autoregressive_path": False,
        },
        "true_ar_baseline": {
            "available": False,
            "true_autoregressive_path": False,
            "same_prompt_suite": False,
            "same_timing_protocol": False,
            "source": None,
        },
        "diagnostic_notes": [
            "Native GGUF-MTP category wrapper around scripts/gguf_mtp_bench.py.",
            "Each prompt/budget is a separate process and model load; tok/s metrics use child JSON cycle timings only, not wrapper subprocess wall time.",
            "off/AR row is derived from B1 target-AR verifier timing and is not a true no-MTP autoregressive baseline.",
            "MTP-vs-AR speed claims are blocked until this harness measures a true AR/no-MTP path over the same prompt suite and timing protocol.",
            (
                "max_output_tokens is active; cycles is an upper bound and each prompt may run fewer verify cycles."
                if max_output_tokens > 0
                else "cycles is verify-cycle count, not llama.cpp max_tokens; accepted drafts add visible output tokens."
            ),
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "repo": repo_provenance(),
        "provenance": artifact_provenance(args),
        "model": model_arg,
        "quant": "UD-Q4_K_M GGUF with MTP blocks",
        "prompt_file": prompts_arg,
        "cycles": cycles_arg,
        "max_output_tokens": max_output_tokens,
        "budgets": sorted(raw),
        "raw_root": raw_root_arg,
        "commands": commands_arg,
        "totals": totals,
        "categories": category_summary,
        "splits": split_summaries,
        "best": best,
        "prompts": [
            {"id": row["id"], "category": row["category"], "prompt_chars": len(row["prompt"]), "prompt_sha256": prompt_sha256(row["prompt"])}
            for row in prompts
        ],
    }
    if true_ar_baseline_json:
        true_ar_path = Path(true_ar_baseline_json)
        true_ar_artifact = true_ar_artifact_from_path(true_ar_path)
        true_ar_schema = validate_true_ar_artifact_schema(true_ar_artifact, label="true AR baseline artifact")
        true_ar_repo = validate_repo_provenance(true_ar_artifact, label="true AR baseline artifact")
        true_ar_commands = validate_command_provenance(true_ar_artifact, label="true AR baseline artifact")
        protocol_args = argparse.Namespace(model=model_arg, prompts=prompts_arg)
        true_ar_protocol = validate_true_ar_protocol_metadata(artifact=true_ar_artifact, args=protocol_args, prompt_count=len(prompts), expected_quant=str(summary["quant"]))
        rows_by_id = validate_true_ar_prompt_rows(artifact=true_ar_artifact, prompts=prompts)
        return attach_true_ar_baseline(summary, rows_by_id=rows_by_id, source=true_ar_path, artifact_schema=true_ar_schema, repo=true_ar_repo, commands=true_ar_commands, protocol=true_ar_protocol)
    return validate_speed_claim_contract(summary)


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    def fmt(value: Any, digits: int = 2) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    lines: list[str] = []
    has_true_ar = (summary.get("true_ar_baseline") or {}).get("available") is True
    lines.append("# hipEngine GGUF-MTP category matrix")
    lines.append("")
    lines.append(f"Raw root: `{summary['raw_root']}`")
    if has_true_ar:
        lines.append("")
        lines.append("> **Diagnostic only:** true no-MTP AR baseline attached, so `vs true AR` is available for same-protocol diagnostics. This artifact is still not a retained speed claim unless `speed_claim_eligible=true` and `performance_claim=true`; `vs verifier off` remains diagnostic telemetry.")
    elif not summary.get("speed_claim_eligible", True):
        lines.append("")
        lines.append("> **Diagnostic only:** the `off` row is derived from B1 target-verifier timing, not a true no-MTP autoregressive run. Do not use `vs verifier off` as a retained MTP speedup claim until a true AR baseline is measured by this harness.")
    splits = summary.get("splits") or {}
    contract = splits.get("contract") or {}
    if contract:
        lines.append("")
        lines.append("## Train / heldout split")
        lines.append(f"Strategy: `{contract.get('strategy')}`")
        lines.append(f"Train prompts: `{', '.join(contract.get('train_ids', []))}`")
        lines.append(f"Heldout prompts: `{', '.join(contract.get('heldout_ids', []))}`")
        lines.append(f"Heldout covers all present categories: `{contract.get('heldout_has_all_present_categories')}`")
        lines.append("")
        true_ar_header = " | vs true AR" if has_true_ar else ""
        true_ar_align = " |---:" if has_true_ar else ""
        lines.append(f"| split | budget | decode tok/s | vs verifier off{true_ar_header} | draft accept | accepted/output | prompts |")
        lines.append(f"|---|---|---:|---:{true_ar_align}|---:|---:|---:|")
        for split_name in ("full", "train", "heldout"):
            metrics = (splits.get(split_name) or {}).get("metrics") or {}
            for label, row in metrics.items():
                if label == "off":
                    continue
                true_ar_cell = f" | {fmt(row.get('mtp_vs_true_ar_decode_ratio'), 3)}" if has_true_ar else ""
                lines.append(
                    f"| {split_name} | {label} | {fmt(row['decode_tok_s_weighted'])} | {fmt(row['mtp_vs_ar_decode_ratio'], 3)}{true_ar_cell} | "
                    f"{fmt(row.get('draft_acceptance'), 4)} | {fmt(row.get('accepted_per_output'), 4)} | {row['prompts']} |"
                )
    lines.append("")
    lines.append("## Total")
    true_ar_header = " | vs true AR" if has_true_ar else ""
    true_ar_align = " |---:" if has_true_ar else ""
    lines.append(f"| budget | decode tok/s | vs verifier off{true_ar_header} | draft accept | accepted/output | output tokens |")
    lines.append(f"|---|---:|---:{true_ar_align}|---:|---:|---:|")
    for label, row in summary["totals"].items():
        true_ar_cell = f" | {fmt(row.get('mtp_vs_true_ar_decode_ratio'), 3)}" if has_true_ar else ""
        lines.append(
            f"| {label} | {fmt(row['decode_tok_s_weighted'])} | {fmt(row['mtp_vs_ar_decode_ratio'], 3)}{true_ar_cell} | "
            f"{fmt(row.get('draft_acceptance'), 4)} | {fmt(row.get('accepted_per_output'), 4)} | {row['total_output_tokens']} |"
        )
    for category, payload in sorted(summary["categories"].items()):
        lines.append("")
        lines.append(f"## {category}")
        lines.append(f"| budget | decode tok/s | vs verifier off{true_ar_header} | draft accept | accepted/output | output tokens |")
        lines.append(f"|---|---:|---:{true_ar_align}|---:|---:|---:|")
        for label, row in payload.items():
            true_ar_cell = f" | {fmt(row.get('mtp_vs_true_ar_decode_ratio'), 3)}" if has_true_ar else ""
            lines.append(
                f"| {label} | {fmt(row['decode_tok_s_weighted'])} | {fmt(row['mtp_vs_ar_decode_ratio'], 3)}{true_ar_cell} | "
                f"{fmt(row.get('draft_acceptance'), 4)} | {fmt(row.get('accepted_per_output'), 4)} | {row['total_output_tokens']} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=0,
        help=(
            "Optional per-prompt output-token budget for llama.cpp server parity. "
            "When >0, --cycles is an upper bound and children clamp speculative "
            "draft length near the tail."
        ),
    )
    parser.add_argument("--budgets", default=DEFAULT_BUDGETS)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse existing per-prompt child JSON files under --raw-root instead of rerunning them; fails if any expected file is missing.",
    )
    parser.add_argument(
        "--true-ar-baseline-json",
        type=Path,
        default=None,
        help=(
            "Optional same-protocol true no-MTP AR baseline artifact with prompt_metrics[]. "
            "When valid, the summary includes mtp_vs_true_ar_decode_ratio for diagnostics."
        ),
    )
    parser.add_argument(
        "--objective-summary-json",
        type=Path,
        default=None,
        help="Read an existing category summary JSON and print guarded objective metrics instead of running benchmarks.",
    )
    parser.add_argument(
        "--objective-budget",
        default=None,
        help="Budget label for --objective-summary-json, e.g. b5 or 5.",
    )
    parser.add_argument(
        "--objective-split",
        choices=("full", "train", "heldout"),
        default=None,
        help="With --objective-summary-json, print only one numeric metric from this split instead of JSON.",
    )
    parser.add_argument(
        "--objective-category",
        default=None,
        help="With --objective-summary-json, print only one numeric metric from this category instead of JSON.",
    )
    parser.add_argument(
        "--objective-field",
        choices=("accepted_per_output", "draft_acceptance", "decode_tok_s_weighted", "mtp_vs_true_ar_decode_ratio"),
        default=None,
        help="With --objective-split or --objective-category, print this numeric objective field as a scalar.",
    )
    parser.add_argument(
        "--objective-output-json",
        type=Path,
        default=None,
        help="With --objective-summary-json, also write the full guarded objective metrics JSON to this artifact path.",
    )
    parser.add_argument(
        "--compare-baseline-summary-json",
        type=Path,
        default=None,
        help="Read an existing baseline category summary JSON for guarded objective comparison.",
    )
    parser.add_argument(
        "--compare-candidate-summary-json",
        type=Path,
        default=None,
        help="Read an existing candidate category summary JSON for guarded objective comparison.",
    )
    parser.add_argument(
        "--compare-budget",
        default=None,
        help="Budget label for compare mode, e.g. b5 or 5. Mutually exclusive with --compare-budgets.",
    )
    parser.add_argument(
        "--compare-budgets",
        default=None,
        help="Comma-separated budget labels for multi-budget compare mode, e.g. 1,2,3. First budget is the primary keep metric; later budgets are non-regression guards.",
    )
    parser.add_argument(
        "--compare-require-pass",
        action="store_true",
        help="In compare mode, exit non-zero when the guarded comparison does not pass.",
    )
    parser.add_argument(
        "--compare-tolerance",
        type=float,
        default=0.0,
        help="Finite non-negative tolerance for guarded comparison regressions; default is exact non-regression.",
    )
    parser.add_argument('--compare-tok-s-tolerance', type=float, help='absolute noise in decode tokens/s')
    parser.add_argument('--compare-ratio-tolerance', type=float, help='absolute noise in the true-AR ratio')
    parser.add_argument('--compare-acceptance-tolerance', type=float, help='absolute change in acceptance fraction')
    parser.add_argument('--compare-guard-acceptance', action='store_true',
                        help='also guard draft acceptance across the full suite, heldouts and categories')
    parser.add_argument(
        "--compare-require-guarded-improvement",
        action="store_true",
        help="In compare mode, exit non-zero unless full-suite tok/s and true-AR ratio improve beyond tolerance.",
    )
    parser.add_argument(
        "--compare-require-draft-acceptance-improvement",
        action="store_true",
        help="In compare mode, exit non-zero unless full-suite draft_acceptance also improves beyond tolerance; use for proposal/selector loops.",
    )
    parser.add_argument(
        "--compare-output-json",
        type=Path,
        default=None,
        help="In compare mode, also write the guarded comparison JSON to this artifact path.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.compare_baseline_summary_json is not None or args.compare_candidate_summary_json is not None:
        if args.compare_baseline_summary_json is None or args.compare_candidate_summary_json is None:
            raise BenchError("compare mode requires --compare-baseline-summary-json and --compare-candidate-summary-json")
        if (args.compare_budget is None) == (args.compare_budgets is None):
            raise BenchError("compare mode requires exactly one of --compare-budget or --compare-budgets")
        baseline_path = args.compare_baseline_summary_json
        candidate_path = args.compare_candidate_summary_json
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        options = dict(
            tolerance=args.compare_tolerance, tok_s_tolerance=args.compare_tok_s_tolerance,
            ratio_tolerance=args.compare_ratio_tolerance, acceptance_tolerance=args.compare_acceptance_tolerance,
            guard_acceptance=args.compare_guard_acceptance,
        )
        if args.compare_budgets is not None:
            comparison = compare_objective_metrics_for_budgets(
                baseline, candidate, parse_budgets(args.compare_budgets), **options,
            )
        else:
            comparison = compare_objective_metrics(baseline, candidate, args.compare_budget, **options)
        comparison["comparison_sources"] = {
            "baseline_summary_json": str(baseline_path),
            "baseline_summary_json_resolved": str(baseline_path.expanduser().resolve(strict=False)),
            "candidate_summary_json": str(candidate_path),
            "candidate_summary_json_resolved": str(candidate_path.expanduser().resolve(strict=False)),
        }
        comparison["comparison_command"] = quote_command([sys.executable, *sys.argv])
        comparison["comparison_cwd"] = str(Path.cwd())
        if args.compare_output_json is not None:
            output_path = args.compare_output_json
            output_resolved = output_path.expanduser().resolve(strict=False)
            input_resolved = {
                baseline_path.expanduser().resolve(strict=False),
                candidate_path.expanduser().resolve(strict=False),
            }
            if output_resolved in input_resolved:
                raise BenchError("--compare-output-json must not overwrite compared summary JSON inputs")
            comparison["comparison_output_json"] = str(output_path)
            comparison["comparison_output_json_resolved"] = str(output_resolved)
        rendered = json.dumps(comparison, indent=2, sort_keys=True) + "\n"
        if args.compare_output_json is not None:
            args.compare_output_json.parent.mkdir(parents=True, exist_ok=True)
            args.compare_output_json.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        if args.compare_require_guarded_improvement and (not comparison["passed"] or not comparison["guarded_improved"]):
            return 2
        if args.compare_require_draft_acceptance_improvement and (not comparison["passed"] or not comparison["draft_acceptance_improved"]):
            return 2
        return 0 if comparison["passed"] or not args.compare_require_pass else 2

    if args.objective_summary_json is not None:
        if args.objective_budget is None:
            raise BenchError("--objective-summary-json requires --objective-budget")
        if args.objective_split is not None and args.objective_category is not None:
            raise BenchError("--objective-split and --objective-category are mutually exclusive")
        if args.objective_split is not None and args.objective_field is None:
            raise BenchError("--objective-split and --objective-field must be provided together")
        if args.objective_category is not None and args.objective_field is None:
            raise BenchError("--objective-category and --objective-field must be provided together")
        if args.objective_field is not None and args.objective_split is None and args.objective_category is None:
            raise BenchError("--objective-field requires --objective-split or --objective-category")
        summary_path = args.objective_summary_json
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = objective_metrics_for_budget(summary, args.objective_budget)
        scalar_value: float | None = None
        if args.objective_split is not None and args.objective_field is not None:
            scalar_value = metrics[args.objective_split][args.objective_field]
        elif args.objective_category is not None and args.objective_field is not None:
            category_metrics = metrics.get("category_metrics")
            if not isinstance(category_metrics, dict) or args.objective_category not in category_metrics:
                raise BenchError(f"--objective-category not found in guarded metrics: {args.objective_category}")
            scalar_value = category_metrics[args.objective_category][args.objective_field]
        if args.objective_output_json is not None:
            output_path = args.objective_output_json
            output_resolved = output_path.expanduser().resolve(strict=False)
            input_resolved = summary_path.expanduser().resolve(strict=False)
            if output_resolved == input_resolved:
                raise BenchError("--objective-output-json must not overwrite the summary JSON input")
            metrics["objective_sources"] = {
                "summary_json": str(summary_path),
                "summary_json_resolved": str(input_resolved),
            }
            metrics["objective_command"] = quote_command([sys.executable, *sys.argv])
            metrics["objective_cwd"] = str(Path.cwd())
            metrics["objective_output_json"] = str(output_path)
            metrics["objective_output_json_resolved"] = str(output_resolved)
        rendered = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
        if args.objective_output_json is not None:
            args.objective_output_json.parent.mkdir(parents=True, exist_ok=True)
            args.objective_output_json.write_text(rendered, encoding="utf-8")
        if scalar_value is not None:
            print(scalar_value)
        else:
            print(rendered, end="")
        return 0

    if args.objective_output_json is not None:
        raise BenchError("--objective-output-json requires --objective-summary-json")

    budgets = parse_budgets(args.budgets)
    prompts = load_prompt_rows(args.prompts)
    if args.limit is not None:
        prompts = prompts[: max(0, int(args.limit))]
    if not prompts:
        raise BenchError("selected prompt list is empty")
    if not args.model.exists():
        raise BenchError(f"model not found: {args.model}")
    if int(args.max_output_tokens) < 0:
        raise BenchError("--max-output-tokens must be non-negative")
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    if args.raw_root is None:
        args.raw_root = Path(f"/tmp/hipengine-gguf-mtp-category-{run_tag}")
    if args.output is None:
        args.output = args.raw_root / "summary-category-off-b1-b5.json"
    args.raw_root.mkdir(parents=True, exist_ok=True)

    commands: list[str] = []
    raw: dict[int, list[dict[str, Any]]] = {}
    for budget in budgets:
        raw[budget] = []
        for row in prompts:
            out = args.raw_root / f"b{budget}" / f"{safe_name(row['id'])}.json"
            log = args.raw_root / f"b{budget}" / f"{safe_name(row['id'])}.log"
            if args.reuse_existing and not args.dry_run:
                if not out.exists():
                    raise BenchError(f"--reuse-existing missing child artifact: {out}")
                child = json.loads(out.read_text(encoding="utf-8"))
                if not isinstance(child, dict):
                    raise BenchError(f"--reuse-existing child artifact must be a JSON object: {out}")
                command = child.get("wrapper", {}).get("command") if isinstance(child.get("wrapper"), dict) else None
                if not isinstance(command, str) or not command:
                    command = quote_command(
                        build_one_command(
                            python=args.python,
                            model=args.model,
                            prompt=row["prompt"],
                            budget=budget,
                            cycles=args.cycles,
                            max_output_tokens=args.max_output_tokens,
                            output=out,
                            extra_args=list(args.extra_arg),
                        )
                    )
                commands.append(command)
                child["suite"] = {
                    "id": row["id"],
                    "category": row["category"],
                    "prompt_file": str(args.prompts),
                }
                child.setdefault("wrapper", {})["command"] = command
                child["wrapper"].setdefault("log", str(log))
                out.write_text(json.dumps(child, indent=2) + "\n", encoding="utf-8")
                child["suite_id"] = row["id"]
                child["suite_category"] = row["category"]
                child["suite_prompt_chars"] = len(row["prompt"])
                raw[budget].append(child)
                print(f"B{budget} {row['id']}: {out} (reused)", flush=True)
                continue
            result = run_one(
                python=args.python,
                model=args.model,
                prompt=row["prompt"],
                budget=budget,
                cycles=args.cycles,
                max_output_tokens=args.max_output_tokens,
                output=out,
                log_path=log,
                extra_args=list(args.extra_arg),
                dry_run=bool(args.dry_run),
            )
            cmd = result["command"] if args.dry_run and isinstance(result, dict) else result["wrapper"]["command"] if isinstance(result, dict) else ""
            commands.append(cmd)
            print(f"B{budget} {row['id']}: {out}", flush=True)
            if args.dry_run:
                continue
            assert result is not None
            result["suite_id"] = row["id"]
            result["suite_category"] = row["category"]
            result["suite_prompt_chars"] = len(row["prompt"])
            # Persist metadata into the child artifact too.
            child = json.loads(out.read_text(encoding="utf-8"))
            child["suite"] = {
                "id": row["id"],
                "category": row["category"],
                "prompt_file": str(args.prompts),
            }
            child.setdefault("wrapper", {})["command"] = result["wrapper"]["command"]
            child["wrapper"]["log"] = result["wrapper"]["log"]
            child["wrapper"]["subprocess_wall_seconds"] = result["wrapper"]["subprocess_wall_seconds"]
            out.write_text(json.dumps(child, indent=2) + "\n", encoding="utf-8")
            result = child
            result["suite_id"] = row["id"]
            result["suite_category"] = row["category"]
            result["suite_prompt_chars"] = len(row["prompt"])
            raw[budget].append(result)

    if args.dry_run:
        dry = {"dry_run": True, "commands": commands, "raw_root": str(args.raw_root)}
        args.output.write_text(json.dumps(dry, indent=2) + "\n", encoding="utf-8")
        return 0

    summary = build_summary(args=args, prompts=prompts, raw=raw, commands=commands)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown(summary, args.output.with_suffix(".md"))
    print(args.output)
    print(args.output.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
