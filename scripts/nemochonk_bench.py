#!/usr/bin/env python3
"""Repeatable real-checkpoint benchmark and profiler for NemoChonk.

Measures resident load time, prompt prefill at several lengths, autoregressive
decode, MTP decode at selected candidate depths, MTP acceptance statistics, and
a single-token decode kernel-event breakdown.  It uses the public ``LLM`` loader
and the same resident generator paths as ``LLM.generate()``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hipengine import LLM
from hipengine.generation.engine_loop import EngineLoopConfig
from hipengine.generation.registry import GenerationRequest


def _default_model_path() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = hf_home / "hub" / "models--mistralai--NemoChonk-Nano-95B-A7B-Preview" / "snapshots"
    if not root.is_dir():
        return None
    candidates = [path for path in root.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _parse_lengths(value: str) -> list[int]:
    lengths = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        length = int(part)
        if length <= 0:
            raise argparse.ArgumentTypeError("lengths must be positive")
        lengths.append(length)
    if not lengths:
        raise argparse.ArgumentTypeError("at least one length is required")
    return lengths


def _parse_depths(value: str) -> list[int]:
    depths = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        depth = int(part)
        if depth <= 0:
            raise argparse.ArgumentTypeError("depths must be positive")
        depths.append(depth)
    if not depths:
        raise argparse.ArgumentTypeError("at least one depth is required")
    return depths


def _unwrap_generator(generator: Any) -> Any:
    seen: set[int] = set()
    while hasattr(generator, "inner") and id(generator) not in seen:
        seen.add(id(generator))
        inner = generator.inner
        if inner is None:
            break
        generator = inner
    return generator


def _sync(runtime: Any) -> None:
    sync = getattr(runtime, "stream_synchronize", None)
    if callable(sync):
        sync(0)


def _make_prompt_ids(tokenizer: Any, prompt: str, length: int) -> tuple[int, ...]:
    base = list(tokenizer.tokenize(prompt))
    if not base:
        base = [int(getattr(tokenizer, "bos_id", 1))]
    repeats = (length + len(base) - 1) // len(base)
    ids = (base * repeats)[:length]
    return tuple(int(token) for token in ids)


def _prefill_runner(runner: Any, token_ids: tuple[int, ...]) -> Any:
    runner.reset()
    chunk = runner.max_tokens
    logits = None
    for offset in range(0, len(token_ids), chunk):
        part = token_ids[offset : offset + chunk]
        last = offset + len(part) >= len(token_ids)
        result = runner.forward(part, compute_logits=last)
        if last:
            logits = result
    _sync(runner.runtime)
    return logits


def _time_prefill(generator: Any, token_ids: tuple[int, ...], repeats: int) -> dict[str, Any]:
    runner = generator._ensure_runner()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        _prefill_runner(runner, token_ids)
        samples.append(time.perf_counter() - started)
    median = statistics.median(samples)
    return {
        "tokens": len(token_ids),
        "seconds": samples,
        "median_seconds": median,
        "median_tok_per_s": len(token_ids) / median if median > 0 else None,
    }


def _generate_once(
    generator: Any,
    request: GenerationRequest,
    *,
    mtp: bool,
) -> tuple[Any, float]:
    started = time.perf_counter()
    if mtp:
        output = generator.generate_speculative_mtp_detailed(request)[0]
    else:
        output = generator.generate_detailed(request)[0]
    _sync(generator._ensure_runner().runtime)
    return output, time.perf_counter() - started


def _aggregate_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    if not stats_list:
        return {}
    numeric_keys = [
        "iterations",
        "drafts_drafted",
        "drafts_accepted",
        "corrections",
        "bonus_tokens",
        "target_forwards",
        "verification_rows",
        "mtp_forwards",
        "emitted_tokens",
        "suffix_lookup_hits",
        "suffix_lookup_tokens",
        "suffix_lookup_accepted",
    ]
    result: dict[str, Any] = {}
    for key in numeric_keys:
        values = [int(item.get(key, 0)) for item in stats_list]
        result[key] = statistics.median(values) if values else 0
    drafted = result.get("drafts_drafted", 0)
    accepted = result.get("drafts_accepted", 0)
    result["draft_acceptance_rate"] = (
        accepted / drafted if drafted else None
    )
    result["correction_positions"] = stats_list[-1].get("correction_positions", [])
    return result


def _profile_decode(generator: Any, prompt_ids: tuple[int, ...]) -> dict[str, Any]:
    runner = generator._ensure_runner()
    runtime = runner.runtime
    if not all(
        callable(getattr(runtime, name, None))
        for name in ("event_create", "event_record", "event_elapsed_time_ms")
    ):
        return {"available": False, "reason": "runtime event timing unavailable"}
    logits = _prefill_runner(runner, prompt_ids)
    next_id = int(np.argmax(np.asarray(logits, dtype=np.float32)[0]))
    records: list[tuple[str, Any, Any]] = []
    original_call = runner.glue._call
    original_gemm_bf16 = runner._gemm_bf16
    original_gemm_f32 = runner._gemm_f32

    def timed_call(symbol: str, argtypes: Any, args: Any) -> Any:
        start = runtime.event_create()
        stop = runtime.event_create()
        runtime.event_record(start, 0)
        try:
            return original_call(symbol, argtypes, args)
        finally:
            runtime.event_record(stop, 0)
            records.append((str(symbol), start, stop))

    def timed_gemm_bf16(x: int, weight: int, out: int, rows: int, in_f: int, out_f: int) -> None:
        start = runtime.event_create()
        stop = runtime.event_create()
        runtime.event_record(start, 0)
        try:
            original_gemm_bf16(x, weight, out, rows, in_f, out_f)
        finally:
            runtime.event_record(stop, 0)
            records.append((f"gemm_bf16_{in_f}x{out_f}", start, stop))

    def timed_gemm_f32(x: int, weight: int, out: int, rows: int, in_f: int, out_f: int) -> None:
        start = runtime.event_create()
        stop = runtime.event_create()
        runtime.event_record(start, 0)
        try:
            original_gemm_f32(x, weight, out, rows, in_f, out_f)
        finally:
            runtime.event_record(stop, 0)
            records.append((f"gemm_f32_{in_f}x{out_f}", start, stop))

    runner.glue._call = timed_call
    runner._gemm_bf16 = timed_gemm_bf16
    runner._gemm_f32 = timed_gemm_f32
    try:
        records.clear()
        runner.forward([next_id], compute_logits=True)
        _sync(runtime)
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for label, start, stop in records:
            elapsed = float(runtime.event_elapsed_time_ms(start, stop))
            totals[label] = totals.get(label, 0.0) + elapsed
            counts[label] = counts.get(label, 0) + 1
            destroy = getattr(runtime, "event_destroy", None)
            if callable(destroy):
                destroy(start)
                destroy(stop)
    finally:
        runner.glue._call = original_call
        runner._gemm_bf16 = original_gemm_bf16
        runner._gemm_f32 = original_gemm_f32
    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    return {
        "available": True,
        "token_id": next_id,
        "total_event_ms": sum(totals.values()),
        "stages": [
            {"name": name, "ms": ms, "calls": counts[name]} for name, ms in ranked
        ],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    model_path = Path(args.model).expanduser().resolve() if args.model else _default_model_path()
    if model_path is None:
        raise SystemExit("--model is required (no default NemoChonk snapshot found)")
    load_started = time.perf_counter()
    llm = LLM(
        str(model_path),
        backend=args.backend,
        max_sequence_length=args.context_length,
    )
    generator = _unwrap_generator(llm._get_text_generator())
    generator.configure_engine_loop(EngineLoopConfig(prefix_cache="off"))  # Every repeat reads its prompt.
    metadata_seconds = time.perf_counter() - load_started
    runner = generator._ensure_runner()
    mtp_runner = generator._ensure_mtp_runner() if generator.supports_speculative_mtp else None
    load_seconds = time.perf_counter() - load_started

    prompt_ids = _make_prompt_ids(generator, args.prompt, len(generator.tokenize(args.prompt)) or 1)
    # Warm up kernels and the resident path once before timing.
    _prefill_runner(runner, prompt_ids)
    if mtp_runner is not None:
        warm_req = GenerationRequest(
            prompts=(args.prompt,),
            max_tokens=2,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        _generate_once(generator, warm_req, mtp=False)
        _generate_once(generator, warm_req, mtp=True)

    prefill = {}
    for length in args.prefill_lengths:
        if length > generator.context_length:
            raise SystemExit(
                f"prefill length {length} exceeds context {generator.context_length}"
            )
        ids = _make_prompt_ids(generator, args.prompt, length)
        prefill[str(length)] = _time_prefill(generator, ids, args.repeats)

    request = GenerationRequest(
        prompts=(args.prompt,),
        max_tokens=args.decode_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        ignore_eos=True,
        seed=args.seed,
    )
    ar_outputs = []
    ar_seconds = []
    for _ in range(args.repeats):
        output, seconds = _generate_once(generator, request, mtp=False)
        ar_outputs.append(output)
        ar_seconds.append(seconds)
    ar_median = statistics.median(ar_seconds)
    ar_tokens = len(ar_outputs[-1].generated_token_ids or ())
    ar = {
        "tokens": ar_tokens,
        "seconds": ar_seconds,
        "median_seconds": ar_median,
        "median_tok_per_s": ar_tokens / ar_median if ar_median > 0 else None,
        "generated_token_ids": list(ar_outputs[-1].generated_token_ids or ()),
        "text": ar_outputs[-1].text,
    }

    mtp_results: dict[str, Any] = {}
    if mtp_runner is not None and args.mtp_depths:
        old_budget = getattr(generator, "speculative_candidate_budget", None)
        try:
            for depth in args.mtp_depths:
                generator.speculative_candidate_budget = depth
                mtp_outputs = []
                mtp_seconds = []
                stats_list = []
                for _ in range(args.repeats):
                    output, seconds = _generate_once(generator, request, mtp=True)
                    mtp_outputs.append(output)
                    mtp_seconds.append(seconds)
                    if generator.last_mtp_stats is not None:
                        stats_list.append(dict(generator.last_mtp_stats))
                mtp_median = statistics.median(mtp_seconds)
                mtp_tokens = len(mtp_outputs[-1].generated_token_ids or ())
                mtp_results[str(depth)] = {
                    "tokens": mtp_tokens,
                    "seconds": mtp_seconds,
                    "median_seconds": mtp_median,
                    "median_tok_per_s": mtp_tokens / mtp_median if mtp_median > 0 else None,
                    "generated_token_ids": list(mtp_outputs[-1].generated_token_ids or ()),
                    "matches_ar": list(mtp_outputs[-1].generated_token_ids or ())
                    == ar["generated_token_ids"],
                    "stats": _aggregate_stats(stats_list),
                }
        finally:
            if old_budget is None:
                if hasattr(generator, "speculative_candidate_budget"):
                    delattr(generator, "speculative_candidate_budget")
            else:
                generator.speculative_candidate_budget = old_budget

    if mtp_runner is not None and args.mtp_adaptive:
        old_budget = getattr(generator, "speculative_candidate_budget", None)
        try:
            if hasattr(generator, "speculative_candidate_budget"):
                delattr(generator, "speculative_candidate_budget")
            adaptive_outputs = []
            adaptive_seconds = []
            adaptive_stats = []
            for _ in range(args.repeats):
                output, seconds = _generate_once(generator, request, mtp=True)
                adaptive_outputs.append(output)
                adaptive_seconds.append(seconds)
                if generator.last_mtp_stats is not None:
                    adaptive_stats.append(dict(generator.last_mtp_stats))
            adaptive_median = statistics.median(adaptive_seconds)
            adaptive_tokens = len(adaptive_outputs[-1].generated_token_ids or ())
            mtp_results["adaptive"] = {
                "tokens": adaptive_tokens,
                "seconds": adaptive_seconds,
                "median_seconds": adaptive_median,
                "median_tok_per_s": adaptive_tokens / adaptive_median
                if adaptive_median > 0
                else None,
                "generated_token_ids": list(
                    adaptive_outputs[-1].generated_token_ids or ()
                ),
                "matches_ar": list(adaptive_outputs[-1].generated_token_ids or ())
                == ar["generated_token_ids"],
                "stats": _aggregate_stats(adaptive_stats),
            }
        finally:
            if old_budget is not None:
                generator.speculative_candidate_budget = old_budget

    profile = None
    if args.profile_stages:
        profile = _profile_decode(generator, prompt_ids)

    result = {
        "schema": "hipengine.nemochonk.bench.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "backend": args.backend,
        "context_length": generator.context_length,
        "load_seconds": load_seconds,
        "metadata_seconds": metadata_seconds,
        "prompt": args.prompt,
        "decode_tokens": args.decode_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repeats": args.repeats,
        "prefill": prefill,
        "ar": ar,
        "mtp": mtp_results,
        "profile_decode": profile,
        "route": {
            "execution_path": getattr(generator, "execution_path", None),
            "supports_speculative_mtp": bool(generator.supports_speculative_mtp),
            "fp8_indexer": bool(getattr(runner, "fp8_indexer", False)),
            "fp8_kv_cache": bool(getattr(runner, "fp8_kv_cache", False)),
            "mtp_fp8_indexer": bool(getattr(mtp_runner, "fp8_indexer", False))
            if mtp_runner is not None
            else None,
            "mtp_fp8_kv_cache": bool(getattr(mtp_runner, "fp8_kv_cache", False))
            if mtp_runner is not None
            else None,
        },
    }
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="NemoChonk snapshot path (default: HF cache snapshot)")
    parser.add_argument("--backend", default="hip_gfx1151")
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument(
        "--prefill-lengths",
        type=_parse_lengths,
        default=_parse_lengths("5,24,64"),
    )
    parser.add_argument("--decode-tokens", type=int, default=24)
    parser.add_argument("--mtp-depths", type=_parse_depths, default=_parse_depths("1,2,3"))
    parser.add_argument(
        "--mtp-adaptive",
        action="store_true",
        help="also benchmark the default adaptive candidate-depth policy",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--profile-stages",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output", help="write the JSON result to this path")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.repeats <= 0:
        raise SystemExit("--repeats must be positive")
    if args.decode_tokens <= 0:
        raise SystemExit("--decode-tokens must be positive")
    result = run(args)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
