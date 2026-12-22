#!/usr/bin/env python3
"""Paired same-host Qwen3.8-27B AR / SoloSpec / MTP benchmark.

Runs the fixed mtpbench code/general/ja suite through the public LLM routes:
AR via ``generate_detailed``, SoloSpec via the explicit provider's
``generate_speculative_detailed``, and MTP via the explicit
``speculative_mtp=True`` request on a separate MTP-enabled LLM. Arms alternate
order across repetitions and every row is checked for exact greedy token-ID
parity with AR. Decode timing excludes prefill.

  scripts/run_gfx1151_bench.sh scripts/qwen38_solospec_bench.py \
      --reps 3 --max-new-tokens 25 --output OUT.json
"""
from __future__ import annotations

import argparse
import json
import platform
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FULL = [
    "code_merge_intervals", "code_topological_sort", "code_lru_cache",
    "code_markdown_table", "general_en_plan", "general_en_explain",
    "general_ja_plan", "general_ja_explain", "mixed_ja_en_translate",
    "mixed_ja_en_review",
]
ARMS = ("ar", "solospec", "mtp")
_ORDER = {
    0: ("ar", "solospec", "mtp"),
    1: ("solospec", "mtp", "ar"),
    2: ("mtp", "ar", "solospec"),
}


def _prompt_text(messages) -> str:
    return "".join(m["content"] for m in messages if m.get("content"))


def _stats(values) -> dict:
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _telemetry(out):
    return getattr(out, "telemetry", None)


def _timing(out) -> dict:
    telemetry = _telemetry(out)
    timing = getattr(telemetry, "timing", None)
    if timing is None and isinstance(telemetry, dict):
        timing = telemetry.get("timing")
    return {
        str(key): float(value)
        for key, value in (timing or {}).items()
        if isinstance(value, (int, float))
    }


def _diagnostics(out) -> dict:
    telemetry = _telemetry(out)
    diagnostics = getattr(telemetry, "diagnostics", None)
    if diagnostics is None and isinstance(telemetry, dict):
        diagnostics = telemetry.get("diagnostics")
    return dict(diagnostics or {})


def _execution_path(out) -> str | None:
    telemetry = _telemetry(out)
    state = getattr(telemetry, "decode_state", None)
    path = getattr(state, "execution_path", None)
    if path is None and isinstance(state, dict):
        path = state.get("execution_path")
    return None if path is None else str(path)


def _compact_diagnostics(arm: str, out) -> dict:
    diagnostics = _diagnostics(out)
    if arm == "solospec":
        keys = (
            "draft_forwards",
            "graph_verify_cycles",
            "mean_acceptance",
            "accepted_draft_tokens",
            "proposed_draft_tokens",
            "draft_s",
            "verify_s",
            "commit_s",
        )
        return {key: diagnostics[key] for key in keys if key in diagnostics}
    if arm == "mtp":
        spec = diagnostics.get("specdec2_mtp2") or {}
        keys = (
            "cycles",
            "generated_draft_tokens",
            "accepted_draft_tokens",
            "accepted_per_draft",
        )
        return {key: spec[key] for key in keys if key in spec}
    return {}


def summarize_measurements(rows: list[dict]) -> dict:
    """Compute arm medians/ranges, paired block cost and exactness."""
    ar_by_case = {
        (row["prompt_id"], row["rep"]): row
        for row in rows
        if row["arm"] == "ar"
    }
    summary = {
        "arms": {},
        "exact_all": True,
        "required_exact_all": True,
        "row_count": len(rows),
    }
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        if not arm_rows:
            continue
        exact = all(bool(row.get("exact_vs_ar")) for row in arm_rows)
        summary["exact_all"] = summary["exact_all"] and exact
        if arm in ("ar", "solospec"):
            summary["required_exact_all"] = summary["required_exact_all"] and exact
        decode_s = sum(row["decode_ms"] / 1000.0 for row in arm_rows)
        tokens = sum(row["generated_tokens"] for row in arm_rows)
        entry = {
            "runs": len(arm_rows),
            "exact_all": exact,
            "exact_mismatches": sum(
                1 for row in arm_rows if not row.get("exact_vs_ar")
            ),
            "weighted_decode_tok_s": (
                tokens / decode_s if decode_s > 0 else None
            ),
            "decode_tok_s": _stats(row["decode_tok_s"] for row in arm_rows),
            "decode_ms": _stats(row["decode_ms"] for row in arm_rows),
            "prefill_ms": _stats(row["prefill_ms"] for row in arm_rows),
        }
        if arm == "solospec":
            accepted_lengths = []
            accepted_per_draft = []
            draft_ms_per_cycle = []
            verify_ms_per_cycle = []
            commit_ms_per_cycle = []
            draft_fraction = []
            block_cost = []
            for row in arm_rows:
                diag = row["diagnostics"]
                cycles = diag.get("draft_forwards")
                accepted = diag.get("accepted_draft_tokens")
                draft_s = diag.get("draft_s")
                verify_s = diag.get("verify_s")
                commit_s = diag.get("commit_s")
                if not cycles:
                    continue
                if accepted is not None:
                    accepted_lengths.append(accepted / cycles + 1.0)
                    accepted_per_draft.append(accepted / cycles)
                if draft_s is not None and verify_s is not None:
                    draft_ms_per_cycle.append(draft_s * 1000.0 / cycles)
                    verify_ms_per_cycle.append(verify_s * 1000.0 / cycles)
                    if commit_s is not None:
                        commit_ms_per_cycle.append(commit_s * 1000.0 / cycles)
                    total = draft_s + verify_s
                    if total > 0:
                        draft_fraction.append(draft_s / total)
                    ar = ar_by_case.get((row["prompt_id"], row["rep"]))
                    if ar and ar["generated_tokens"] > 0 and ar["decode_ms"] > 0:
                        ar_step_s = (ar["decode_ms"] / 1000.0) / ar["generated_tokens"]
                        block_cost.append((total / cycles) / ar_step_s)
            entry.update({
                "accepted_length": _stats(accepted_lengths),
                "accepted_per_draft": _stats(accepted_per_draft),
                "draft_ms_per_cycle": _stats(draft_ms_per_cycle),
                "verify_ms_per_cycle": _stats(verify_ms_per_cycle),
                "commit_ms_per_cycle": _stats(commit_ms_per_cycle),
                "draft_fraction": _stats(draft_fraction),
                "block_cost_ar_steps": _stats(block_cost),
            })
        elif arm == "mtp":
            accepted_lengths = []
            accepted_per_draft = []
            block_cost = []
            for row in arm_rows:
                diag = row["diagnostics"]
                cycles = diag.get("cycles")
                accepted = diag.get("accepted_draft_tokens")
                if not cycles:
                    continue
                if accepted is not None:
                    accepted_lengths.append(accepted / cycles + 1.0)
                    accepted_per_draft.append(accepted / cycles)
                timing = row["timing"]
                draft_ms = timing.get(
                    "draft_propose_ms",
                    timing.get("specdec2_mtp2_proposal_ms"),
                )
                verify_ms = timing.get(
                    "target_verify_ms",
                    timing.get("specdec2_mtp2_target_ms"),
                )
                ar = ar_by_case.get((row["prompt_id"], row["rep"]))
                if (
                    draft_ms is not None
                    and verify_ms is not None
                    and ar
                    and ar["generated_tokens"] > 0
                    and ar["decode_ms"] > 0
                ):
                    ar_step_s = (ar["decode_ms"] / 1000.0) / ar["generated_tokens"]
                    block_cost.append(
                        ((draft_ms + verify_ms) / 1000.0 / cycles) / ar_step_s
                    )
            entry.update({
                "accepted_length": _stats(accepted_lengths),
                "accepted_per_draft": _stats(accepted_per_draft),
                "block_cost_ar_steps": _stats(block_cost),
            })
        summary["arms"][arm] = entry

    ar_entry = summary["arms"].get("ar")
    if ar_entry and ar_entry.get("weighted_decode_tok_s"):
        ar_rate = ar_entry["weighted_decode_tok_s"]
        for arm, entry in summary["arms"].items():
            rate = entry.get("weighted_decode_tok_s")
            entry["ratio_vs_ar"] = (
                None if not rate or not ar_rate else rate / ar_rate
            )
    return summary


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return ""


def _measure(llm, arm: str, prompt_ids: list[int], max_new_tokens: int):
    from hipengine import SamplingParams

    params = SamplingParams(
        max_tokens=max_new_tokens,
        temperature=0.0,
        ignore_eos=True,
        speculative_mtp=(arm == "mtp"),
    )
    started = time.perf_counter()
    if arm == "ar":
        out, = llm.generate_detailed([prompt_ids], params)
    elif arm == "solospec":
        out, = llm.generate_speculative_detailed([prompt_ids], params)
    elif arm == "mtp":
        out, = llm.generate_speculative_mtp_detailed([prompt_ids], params)
    else:
        raise ValueError(f"unknown arm {arm}")
    wall_s = time.perf_counter() - started
    timing = _timing(out)
    prefill_ms = float(timing.get("prefill_ms", 0.0))
    decode_ms = float(timing.get("decode_ms", 0.0))
    if decode_ms <= 0.0:
        decode_ms = max(0.001, (wall_s * 1000.0) - prefill_ms)
    token_ids = list(out.generated_token_ids or ())
    decode_tok_s = (
        len(token_ids) / (decode_ms / 1000.0) if decode_ms > 0 else 0.0
    )
    return {
        "arm": arm,
        "generated_tokens": len(token_ids),
        "output_ids": token_ids,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "decode_tok_s": decode_tok_s,
        "wall_s": wall_s,
        "execution_path": _execution_path(out),
        "timing": timing,
        "diagnostics": _compact_diagnostics(arm, out),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="/models/gguf/Qwen3.8-27B-Q4_K_M.gguf")
    ap.add_argument("--adapter", default="/models/solospec/Qwen3.8-27B-SoloSpec")
    ap.add_argument(
        "--prompts-file",
        default="benchmarks/prompts/mtpbench-code-general-ja.jsonl",
    )
    ap.add_argument("--max-new-tokens", type=int, default=25)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--candidate-budget", type=int, default=32)
    ap.add_argument("--backend", default="hip_gfx1151")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.reps < 1 or args.max_new_tokens < 2:
        ap.error("require reps >= 1 and max-new-tokens >= 2")
    if args.candidate_budget < 2:
        ap.error("require candidate-budget >= 2")
    if not Path(args.model).exists():
        ap.error(f"model not found: {args.model}")
    if not Path(args.adapter).is_dir():
        ap.error(f"adapter directory not found: {args.adapter}")

    with open(args.prompts_file, encoding="utf-8") as handle:
        rows = {row["id"]: row for row in map(json.loads, handle)}
    chosen = [rows[prompt_id] for prompt_id in FULL]

    from hipengine import LLM
    from hipengine.benchmark.provenance import collect_artifact_provenance

    solospec_llm = LLM(
        args.model,
        backend=args.backend,
        quant="gguf_q4_k_m",
        speculative_provider="solospec",
        draft_model=args.adapter,
        speculative_candidate_budget=args.candidate_budget,
        max_sequence_length=4096,
        max_active_requests=1,
        prefix_cache="off",
        speculative_mtp_serving="off",
    )
    mtp_llm = LLM(
        args.model,
        backend=args.backend,
        quant="gguf_q4_k_m",
        max_sequence_length=4096,
        max_active_requests=1,
        prefix_cache="off",
        speculative_mtp_serving="opt_in",
    )
    try:
        generator = solospec_llm._get_text_generator()
        prompt_ids_by_id = {
            row["id"]: list(generator.tokenize(_prompt_text(row["messages"])))
            for row in chosen
        }
        # Discarded warmup uploads the adapter/LoRA state and opens both LLMs.
        warmup_ids = prompt_ids_by_id[chosen[0]["id"]]
        for arm in ARMS:
            llm = solospec_llm if arm != "mtp" else mtp_llm
            _measure(llm, arm, warmup_ids, args.max_new_tokens)

        measurements = []
        for rep in range(args.reps):
            order = _ORDER[rep % len(_ORDER)]
            for row in chosen:
                prompt_id = row["id"]
                prompt_ids = prompt_ids_by_id[prompt_id]
                case_rows = {}
                for arm in order:
                    llm = solospec_llm if arm != "mtp" else mtp_llm
                    measured = _measure(llm, arm, prompt_ids, args.max_new_tokens)
                    measured.update({
                        "prompt_id": prompt_id,
                        "rep": rep,
                        "order": list(order).index(arm),
                    })
                    case_rows[arm] = measured
                ar_ids = case_rows["ar"]["output_ids"]
                for arm in order:
                    measured = case_rows[arm]
                    measured["exact_vs_ar"] = (
                        True if arm == "ar" else measured["output_ids"] == ar_ids
                    )
                    measurements.append(measured)
                    print(
                        f"{prompt_id} rep={rep} {arm}: "
                        f"{measured['decode_tok_s']:.2f} tok/s "
                        f"tokens={measured['generated_tokens']} "
                        f"exact={measured['exact_vs_ar']} "
                        f"path={measured['execution_path']}",
                        flush=True,
                    )
            print(f"rep {rep + 1}/{args.reps} done", flush=True)
    finally:
        solospec_llm.close()
        mtp_llm.close()

    summary = summarize_measurements(measurements)
    status = (
        "accepted" if summary["required_exact_all"] else "rejected_correctness"
    )
    artifact = {
        "schema": 1,
        "kind": "qwen38_27b_solospec_paired_benchmark",
        "status": status,
        "performance_claim": summary["required_exact_all"],
        "provenance": collect_artifact_provenance(
            repo_root=REPO_ROOT,
            configured_backend=args.backend,
            model_path=args.model,
            quant="gguf_q4_k_m",
            command=[sys.executable, *sys.argv],
            timing_protocol=(
                "paired alternating public LLM routes; decode_ms excludes prefill; "
                "one discarded warmup per arm"
            ),
            warmups=1,
            repetitions=args.reps,
            host_name=platform.node(),
        ),
        "protocol": {
            "prompts_file": args.prompts_file,
            "suite": "mtpbench-code-general-ja (10 prompts)",
            "prompt_ids": FULL,
            "max_new_tokens": args.max_new_tokens,
            "reps": args.reps,
            "arms": list(ARMS),
            "arm_order_by_rep": {
                str(rep): list(_ORDER[rep % len(_ORDER)])
                for rep in range(args.reps)
            },
            "adapter": args.adapter,
            "soloSpec_block_width": args.candidate_budget,
            "exactness": "greedy token-ID parity against paired AR",
            "timing": "decode_ms from public telemetry; excludes prefill",
            "block_cost": "(draft + verify wall) / AR step time",
        },
        "summary": summary,
        "rows": measurements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    solospec = summary["arms"].get("solospec", {})
    mtp = summary["arms"].get("mtp", {})
    ar = summary["arms"].get("ar", {})
    print(
        f"AR {ar.get('weighted_decode_tok_s', 0):.2f} tok/s | "
        f"SoloSpec {solospec.get('weighted_decode_tok_s', 0):.2f} tok/s "
        f"({solospec.get('ratio_vs_ar', 0):.2f}x, "
        f"accepted={solospec.get('accepted_length', {}).get('median', 0):.2f}, "
        f"block={solospec.get('block_cost_ar_steps', {}).get('median', 0):.2f} AR steps) | "
        f"MTP {mtp.get('weighted_decode_tok_s', 0):.2f} tok/s "
        f"({mtp.get('ratio_vs_ar', 0):.2f}x) | exact={summary['exact_all']}",
        flush=True,
    )
    return 0 if summary["required_exact_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
