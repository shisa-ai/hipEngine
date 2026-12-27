#!/usr/bin/env python3
"""Measure single-request prefill tok/s across prompt lengths.

Uses the same four canonical categories and per-model prefill timing boundaries
as the 2026-12-22 gfx1151 release script. Defaults to a single output token so
4096-token prompts do not pay 129 decode steps; pass --output-tokens 129 to
capture a release-workload decode median too. Run from a clean checkout.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from hipengine import LLM, SamplingParams
from hipengine.benchmark.provenance import collect_model_identity
from hipengine.core.memory import memory_stats
from scripts import qwen4exp_canonical_ar_bench as canon

FAMILIES = (
    "q4",
    "moe",
    "ud",
    "paro",
    "dense",
    "flash",
    "gemma",
    "muse",
    "nemo",
    "ornith",
    "packed",
    "hy4",
    "hy4-draft",
    "laguna",
    "maple",
)


def stamp_first(owner, method, split):
    original = getattr(owner, method)

    def timed(*args, **kwargs):
        result = original(*args, **kwargs)
        if not split:
            split.append(time.perf_counter())
        return result

    setattr(owner, method, timed)


def stamp_last(owner, method, split):
    """For generators that call ``method`` once per piece of a long prompt."""

    original = getattr(owner, method)

    def timed(*args, **kwargs):
        result = original(*args, **kwargs)
        split[:] = [time.perf_counter()]
        return result

    setattr(owner, method, timed)


def parse_lengths(value: str) -> list[int]:
    lengths = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not lengths or any(length <= 0 for length in lengths):
        raise argparse.ArgumentTypeError("lengths must be positive comma-separated integers")
    return lengths


def parse_categories(value: str) -> list[str]:
    categories = [part.strip() for part in value.split(",") if part.strip()]
    unknown = sorted(set(categories) - set(canon.CANONICAL_CATEGORIES))
    if not categories or unknown:
        raise argparse.ArgumentTypeError(
            f"categories must be from {', '.join(canon.CANONICAL_CATEGORIES)}"
        )
    return categories


def stats(values: list[float]) -> dict[str, float]:
    median = statistics.median(values)
    return {
        "min": min(values),
        "median": median,
        "max": max(values),
        "relative_stdev": statistics.stdev(values) / median if len(values) > 1 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lengths", default="512,1024,4096", type=parse_lengths)
    parser.add_argument("--categories", default=",".join(canon.CANONICAL_CATEGORIES), type=parse_categories)
    parser.add_argument("--output-tokens", type=int, default=1)
    parser.add_argument("--max-sequence-length", type=int, default=8192)
    parser.add_argument("--visits", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.output_tokens <= 0 or args.visits <= 0:
        parser.error("output-tokens and visits must be positive")
    if max(args.lengths) + args.output_tokens > args.max_sequence_length:
        parser.error("max-sequence-length must cover the longest prompt plus output tokens")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True):
        parser.error("run from a clean checkout")

    family = args.family
    split: list[float] = []
    sessions: list = []
    if family in ("dense", "moe", "ud", "ornith"):
        from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner

        stamp_first(Qwen35GGUFResidentModelRunner, "_finish_native_prefill", split)
    elif family == "paro":
        from hipengine.generation.qwen35_paro import Qwen35ParoResidentModelRunner

        original_prefill_batch = Qwen35ParoResidentModelRunner.prefill_batch

        def timed_prefill_batch(self, work, *args, **kwargs):
            result = original_prefill_batch(self, work, *args, **kwargs)
            for request_id in work.request_ids:
                row = self._row(request_id)
                if row.prefill_tokens_seen >= len(row.prompt_ids):
                    split.append(time.perf_counter())
                    break
            return result

        Qwen35ParoResidentModelRunner.prefill_batch = timed_prefill_batch
    elif family == "nemo":
        from hipengine.generation.nemochonk import NemochonkResidentModelRunner

        stamp_first(NemochonkResidentModelRunner, "prefill_batch", split)
    elif family == "packed":
        from hipengine.generation.inkling2_gguf_resident import Inkling2ResidentRunner

        original_prefill_batch = Inkling2ResidentRunner.prefill_batch

        def timed_prefill_batch(self, work, *args, **kwargs):
            result = original_prefill_batch(self, work, *args, **kwargs)
            split[:] = [time.perf_counter()]
            return result

        Inkling2ResidentRunner.prefill_batch = timed_prefill_batch
    elif family == "gemma":
        from hipengine.runtime.gemma4 import Gemma4Runner

        stamp_first(Gemma4Runner, "forward_argmax", split)
    elif family in ("hy4", "hy4-draft"):
        from hipengine.generation.hy4_gguf import Hy4GGUFGenerator

        make_session = Hy4GGUFGenerator._make_session

        def timed_session(self, *args, **kwargs):
            session = make_session(self, *args, **kwargs)
            assert (type(session).__name__ == "Hy4DflySession") == (family == "hy4-draft")
            sessions[:] = [session]
            prefill_chunk = session.prefill_chunk

            def timed_prefill_chunk(*args, **kwargs):
                result = prefill_chunk(*args, **kwargs)
                split[:] = [time.perf_counter()]
                return result

            session.prefill_chunk = timed_prefill_chunk
            return session

        Hy4GGUFGenerator._make_session = timed_session
    elif family == "laguna":
        from hipengine.runtime.laguna_gguf_runner import LagunaGGUFResidentSession

        stamp_last(LagunaGGUFResidentSession, "prefill", split)
    elif family == "maple":
        from hipengine.runtime.maple import MapleRunner

        stamp_last(MapleRunner, "prefill_native", split)
    else:
        assert family in ("flash", "q4", "muse")

    src = canon.DEFAULT_SOURCE_PROMPTS
    report = {
        "model_path": args.model,
        "family": family,
        "host": canon._host_metadata(),
        "command": sys.argv,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": False,
        "source_sha256": canon.sha256_path(src),
        "workload": {
            "categories": args.categories,
            "prompt_lengths": args.lengths,
            "output_tokens": args.output_tokens,
            "max_sequence_length": args.max_sequence_length,
            "visits": args.visits,
            "prefix_cache": "off",
            "speculative_mtp_serving": "off",
            "temperature": 0,
            "ignore_eos": True,
        },
        "rows": [],
    }
    report["host"].pop("machine_id", None)
    report["model_identity"] = collect_model_identity(args.model)

    with closing(
        LLM(
            args.model,
            backend="hip_gfx1151",
            max_sequence_length=args.max_sequence_length,
            max_active_requests=1,
            prefix_cache="off",
            speculative_mtp_serving="off",
        )
    ) as llm:
        g = llm._get_text_generator()
        if family in ("nemo", "paro", "laguna", "maple"):
            assert llm.resolved_execution_profile is None
            assert llm.execution_profile_manifest_sha256 is None
        else:
            assert llm.resolved_execution_profile == "production"
            assert not llm.execution_profile_fell_back_to_strict
        if family in ("hy4", "hy4-draft"):
            getattr(g, "_inner", g).drafting = family == "hy4-draft"
            report["workload"]["drafting"] = family == "hy4-draft"
        report["execution_profile"] = llm.resolved_execution_profile
        report["manifest"] = llm.execution_profile_manifest_sha256
        material = canon._read_prompt_rows(src)
        cases: dict[tuple[str, int], tuple[int, ...]] = {}
        for length in args.lengths:
            for category in args.categories:
                text, _ = canon._category_material(material, category)
                if family in ("q4", "flash"):
                    ids = canon._exact_case_tokens(
                        g.tokenizer, category_material=text, target_tokens=length
                    )
                else:
                    ids = list(g.tokenize(text))
                    ids = (ids * (length // len(ids) + 1))[:length]
                assert len(ids) == length, (length, category, len(ids))
                cases[(category, length)] = tuple(ids)

        params = SamplingParams(
            max_tokens=args.output_tokens,
            temperature=0,
            ignore_eos=True,
        )
        refs: dict[tuple[str, int], tuple[int, ...]] = {}
        for visit in range(-1, args.visits):
            for (category, length), ids in cases.items():
                split.clear()
                start = time.perf_counter()
                out, = llm.generate_detailed([ids], params)
                end = time.perf_counter()
                diag = getattr(out.telemetry, "diagnostics", None) or {}
                assert not (diag.get("prefix_cache", {}) or {}).get("reused_tokens")
                if family in ("q4", "flash"):
                    phases = diag["request_phases"]
                    assert phases["complete"]
                    assert phases["decode_transitions"] == args.output_tokens - 1
                    assert not phases["cached_prompt_tokens"]
                    prefill_s = phases["prefill_wall_ms"] / 1000.0
                    decode_s = phases["decode_wall_ms"] / 1000.0
                elif family == "muse":
                    prefill_s = g.last_prefill_seconds
                    decode_s = float(getattr(g, "last_decode_seconds", 0.0) or 0.0)
                    graph = diag.get("decode_graph")
                    if graph is not None:
                        assert not graph.get("fallback")
                else:
                    first = split[-1]
                    prefill_s = first - start
                    decode_s = end - first
                seq = tuple(int(token) for token in out.generated_token_ids)
                if family == "nemo":
                    assert out.text == g.tokenizer.decode(list(seq), skip_special=False)
                assert len(seq) == args.output_tokens
                assert out.prompt_tokens in (None, length)
                assert refs.setdefault((category, length), seq) == seq
                assert 0 < prefill_s <= end - start + 0.05
                if args.output_tokens > 1:
                    assert 0 < decode_s < end - start
                wall_s = end - start
                print(
                    f"{length} {category} {visit} prefill={length / prefill_s:.1f} tok/s "
                    f"wall={wall_s:.3f}s",
                    flush=True,
                )
                report["rows"].append(
                    {
                        "length": length,
                        "category": category,
                        "visit": visit,
                        "prompt": canon.token_ids_sha256(ids),
                        "output": canon.token_ids_sha256(seq),
                        "unique": len(set(seq)),
                        "prefill_s": prefill_s,
                        "decode_s": decode_s,
                        "wall_s": wall_s,
                    }
                )
                if family == "hy4-draft":
                    report["rows"][-1].update(sessions[-1].stats)
        report["peak_allocated_bytes"] = memory_stats()["peak_allocated_bytes"]

    summary = {}
    for length in args.lengths:
        rates = [
            length / row["prefill_s"]
            for row in report["rows"]
            if row["length"] == length and row["visit"] >= 0
        ]
        walls = [
            row["wall_s"]
            for row in report["rows"]
            if row["length"] == length and row["visit"] >= 0
        ]
        summary[str(length)] = {
            "prefill_tok_s": stats(rates),
            "wall_s": stats(walls),
        }
        if args.output_tokens > 1:
            decode_rates = [
                (args.output_tokens - 1) / row["decode_s"]
                for row in report["rows"]
                if row["length"] == length and row["visit"] >= 0
            ]
            summary[str(length)]["decode_tok_s"] = stats(decode_rates)
        print(
            f"{length}: prefill {summary[str(length)]['prefill_tok_s']['median']:.1f} tok/s "
            f"(min {summary[str(length)]['prefill_tok_s']['min']:.1f}, "
            f"max {summary[str(length)]['prefill_tok_s']['max']:.1f}, "
            f"rel stdev {summary[str(length)]['prefill_tok_s']['relative_stdev']:.3f})"
        )
        if args.output_tokens > 1:
            print(
                f"{length}: decode {summary[str(length)]['decode_tok_s']['median']:.1f} tok/s "
                f"(min {summary[str(length)]['decode_tok_s']['min']:.1f}, "
                f"max {summary[str(length)]['decode_tok_s']['max']:.1f})"
            )
    report["summary"] = summary
    assert "torch" not in sys.modules
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
