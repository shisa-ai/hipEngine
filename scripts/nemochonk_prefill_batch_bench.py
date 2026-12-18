#!/usr/bin/env python3
"""A/B benchmark for NemoChonk multi-request prefill batching and TTFT."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.nemochonk import NemochonkGenerator
from hipengine.generation.registry import GenerationRequest
from hipengine.loading.safetensors import load_weight_index
from hipengine.models.nemochonk import NEMOCHONK

_PROMPTS = (
    "The capital of France is",
    "In the beginning, the universe was",
    "Write a Python function to sort a list of integers.",
    "The quick brown fox jumps over the lazy dog.",
    "Photosynthesis converts sunlight into chemical energy.",
    "A train leaves Paris at noon and arrives in Lyon.",
    "The history of the Roman Empire spans many centuries.",
    "To bake sourdough bread you need flour, water, salt and starter.",
)


def _default_model_path() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = hf_home / "hub" / "models--mistralai--NemoChonk-Nano-95B-A7B-Preview" / "snapshots"
    if not root.is_dir():
        return None
    candidates = [path for path in root.iterdir() if path.is_dir()]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _prompts(generator: NemochonkGenerator, length: int, width: int) -> tuple[tuple[int, ...], ...]:
    prompts = []
    for text in _PROMPTS[:width]:
        base = tuple(int(token) for token in generator.tokenizer.encode_special(text))
        if not base:
            raise RuntimeError("prompt tokenization produced no tokens")
        prompts.append((base * ((length + len(base) - 1) // len(base)))[:length])
    return tuple(prompts)


def _run(
    adapter: SubmitPollTextGenerator,
    prompts: Sequence[tuple[int, ...]],
    *,
    max_tokens: int,
    mtp: bool,
) -> dict[str, Any]:
    requests = [
        GenerationRequest(
            prompts=(prompt,),
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        for prompt in prompts
    ]
    started = time.perf_counter()
    submissions = [
        adapter.submit_speculative_detailed(request)
        if mtp
        else adapter.submit_detailed(request)
        for request in requests
    ]
    first_token: dict[int, float] = {}
    ticks = 0
    while not all(adapter.generation_complete(s) for s in submissions):
        events = adapter.poll(max_ticks=1)
        now = time.perf_counter() - started
        for event in events:
            request_id = event.request_id
            if request_id is None:
                continue
            if event.kind == "token" and int(request_id) not in first_token:
                first_token[int(request_id)] = now
            elif event.kind == "completed" and int(request_id) not in first_token:
                first_token[int(request_id)] = now
        ticks += 1
        if ticks > 4000:
            raise RuntimeError("prefill batch benchmark stalled")
    elapsed = time.perf_counter() - started
    outputs = [adapter.take_result(s)[0] for s in submissions]
    ttfts = [
        first_token.get(int(s.request_ids[0]), elapsed)
        for s in submissions
    ]
    return {
        "seconds": elapsed,
        "ttft_seconds": ttfts,
        "median_ttft_seconds": statistics.median(ttfts),
        "max_ttft_seconds": max(ttfts),
        "outputs": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="NemoChonk snapshot path")
    parser.add_argument("--backend", default="hip_gfx1151")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--prompt-length", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--packed-rows",
        type=int,
        default=0,
        help="packed-arm row override (0 uses the production dynamic property)",
    )
    parser.add_argument("--output", help="write the JSON result to this path")
    args = parser.parse_args()
    model_path = Path(args.model).resolve() if args.model else _default_model_path()
    if model_path is None or not model_path.is_dir():
        raise SystemExit("NemoChonk snapshot not found; pass --model")
    index = load_weight_index(model_path)
    generator = NemochonkGenerator(
        model_path=model_path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend=args.backend,
        context_length=args.context_length,
    )
    adapter = SubmitPollTextGenerator(
        generator,
        capacity=args.width,
        config=EngineLoopConfig(
            max_active_requests=args.width,
            max_prefill_chunk_tokens=512,
            prefill_decode_policy="protect_ttft",
            prefix_cache="off",
        ),
    )
    try:
        prompts = _prompts(generator, args.prompt_length, args.width)
        # Warm kernels and both resident routes before timing either arm.
        for mtp in (False, True):
            _run(adapter, prompts, max_tokens=2, mtp=mtp)
        arms: dict[str, Any] = {}
        packed_override = (
            None if int(args.packed_rows) <= 0 else int(args.packed_rows)
        )
        for name, packed_rows in (("serial", 1), ("packed", packed_override)):
            adapter._runner.packed_prefill_max_rows = packed_rows
            mode_results: dict[str, Any] = {}
            for mode, mtp in (("ar", False), ("mtp", True)):
                prefill_runs = []
                full_runs = []
                for _ in range(args.repeats):
                    prefill_runs.append(
                        _run(adapter, prompts, max_tokens=1, mtp=mtp)
                    )
                    full_runs.append(
                        _run(
                            adapter,
                            prompts,
                            max_tokens=args.decode_tokens + 1,
                            mtp=mtp,
                        )
                    )
                prefill_median = statistics.median(
                    run["seconds"] for run in prefill_runs
                )
                full_median = statistics.median(
                    run["seconds"] for run in full_runs
                )
                decode_median = max(0.0, full_median - prefill_median)
                mode_results[mode] = {
                    "prefill_seconds": prefill_runs[0]["seconds"],
                    "prefill_median_seconds": prefill_median,
                    "prefill_ttft_seconds": prefill_runs[-1]["ttft_seconds"],
                    "median_ttft_seconds": prefill_runs[-1][
                        "median_ttft_seconds"
                    ],
                    "max_ttft_seconds": prefill_runs[-1]["max_ttft_seconds"],
                    "full_median_seconds": full_median,
                    "decode_median_seconds": decode_median,
                    "decode_aggregate_tok_per_s": (
                        args.width * args.decode_tokens / decode_median
                        if decode_median > 0
                        else None
                    ),
                    "generated_token_ids": [
                        list(output.generated_token_ids)
                        for output in full_runs[-1]["outputs"]
                    ],
                }
            arms[name] = mode_results
        parity = {}
        for mode in ("ar", "mtp"):
            serial_ids = arms["serial"][mode]["generated_token_ids"]
            packed_ids = arms["packed"][mode]["generated_token_ids"]
            parity[mode] = serial_ids == packed_ids
        result = {
            "schema": "hipengine.nemochonk.prefill_batch_bench.v1",
            "model_path": str(model_path),
            "context_length": args.context_length,
            "width": args.width,
            "prompt_length": args.prompt_length,
            "decode_tokens": args.decode_tokens,
            "repeats": args.repeats,
            "arms": arms,
            "parity": parity,
        }
        payload = json.dumps(result, indent=2)
        print(payload)
        if args.output:
            Path(args.output).write_text(payload + "\n")
    finally:
        adapter.close()
        generator.close()


if __name__ == "__main__":
    main()
