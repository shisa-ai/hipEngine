#!/usr/bin/env python3
"""Repeatable NemoChonk MTP serving evidence across resident widths.

Measures AR and adaptive MTP aggregate decode for resident widths 1-8 on the
real checkpoint, using both an all-accepted repeated prompt and distinct
prompts with mixed draft acceptance.  Outputs a JSON artifact that records the
per-width AR/MTP timings, acceptance statistics and token parity checks.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.nemochonk import NemochonkGenerator
from hipengine.generation.registry import GenerationRequest
from hipengine.loading.safetensors import load_weight_index
from hipengine.models.nemochonk import NEMOCHONK

_DISTINCT_PROMPTS = (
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
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _prompt_ids(tokenizer: Any, text: str, length: int) -> tuple[int, ...]:
    base = list(tokenizer.encode_special(text))
    if not base:
        raise ValueError("prompt produced no tokens")
    repeats = (length + len(base) - 1) // len(base)
    return tuple(int(token) for token in (base * repeats)[:length])


def _run_batch(
    adapter: SubmitPollTextGenerator,
    prompts: tuple[tuple[int, ...], ...],
    max_tokens: int,
    *,
    mtp: bool,
) -> tuple[list[Any], float]:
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
        (
            adapter.submit_speculative_detailed(request)
            if mtp
            else adapter.submit_detailed(request)
        )
        for request in requests
    ]
    ticks = 0
    while not all(adapter.generation_complete(s) for s in submissions):
        adapter.poll(max_ticks=1)
        ticks += 1
        if ticks > 4000:
            raise RuntimeError("resident NemoChonk benchmark stalled")
    outputs = [adapter.take_result(s)[0] for s in submissions]
    return outputs, time.perf_counter() - started


def _measure_width(
    adapter: SubmitPollTextGenerator,
    prompts: tuple[tuple[int, ...], ...],
    *,
    prompt_tokens: int,
    decode_tokens: int,
) -> dict[str, Any]:
    width = len(prompts)
    _run_batch(adapter, prompts, 2, mtp=False)
    _run_batch(adapter, prompts, 2, mtp=True)
    ar_prefill_outputs, ar_prefill_s = _run_batch(adapter, prompts, 1, mtp=False)
    ar_outputs, ar_full_s = _run_batch(
        adapter, prompts, decode_tokens + 1, mtp=False
    )
    mtp_prefill_outputs, mtp_prefill_s = _run_batch(adapter, prompts, 1, mtp=True)
    mtp_outputs, mtp_full_s = _run_batch(
        adapter, prompts, decode_tokens + 1, mtp=True
    )
    del ar_prefill_outputs, mtp_prefill_outputs
    ar_ids = [tuple(o.generated_token_ids) for o in ar_outputs]
    mtp_ids = [tuple(o.generated_token_ids) for o in mtp_outputs]
    if ar_ids != mtp_ids:
        raise RuntimeError(f"AR/MTP token mismatch at width {width}")
    ar_decode_s = ar_full_s - ar_prefill_s
    mtp_decode_s = mtp_full_s - mtp_prefill_s
    ar_agg = width * decode_tokens / ar_decode_s
    mtp_agg = width * decode_tokens / mtp_decode_s
    specs = [
        o.telemetry.diagnostics["specdec2_mtp2"] for o in mtp_outputs
    ]
    cycles = sum(int(s["cycles"]) for s in specs)
    drafted = sum(int(s["generated_draft_tokens"]) for s in specs)
    accepted = sum(int(s["accepted_draft_tokens"]) for s in specs)
    return {
        "width": width,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": decode_tokens,
        "ar": {
            "prefill_s": ar_prefill_s,
            "full_s": ar_full_s,
            "decode_s": ar_decode_s,
            "aggregate_tok_s": ar_agg,
            "per_row_tok_s": ar_agg / width,
        },
        "mtp_adaptive": {
            "prefill_s": mtp_prefill_s,
            "full_s": mtp_full_s,
            "decode_s": mtp_decode_s,
            "aggregate_tok_s": mtp_agg,
            "per_row_tok_s": mtp_agg / width,
            "cycles": cycles,
            "drafted": drafted,
            "accepted": accepted,
            "acceptance_rate": accepted / drafted if drafted else 0.0,
            "depth_histograms": [
                dict(s.get("selected_depth_histogram") or {}) for s in specs
            ],
        },
        "mtp_to_ar": mtp_agg / ar_agg,
        "tokens_match": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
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
        capacity=args.capacity,
        config=EngineLoopConfig(
            max_active_requests=args.capacity,
            max_prefill_chunk_tokens=512,
            prefill_decode_policy="protect_ttft",
        ),
    )
    try:
        tokenizer = generator.tokenizer
        same_prompt = _prompt_ids(
            tokenizer, args.prompt, args.prompt_tokens
        )
        distinct_prompts = tuple(
            _prompt_ids(tokenizer, text, args.prompt_tokens)
            for text in _DISTINCT_PROMPTS
        )
        rows: list[dict[str, Any]] = []
        for width in range(1, args.capacity + 1):
            rows.append(
                {
                    "scenario": "all_accepted",
                    **_measure_width(
                        adapter,
                        (same_prompt,) * width,
                        prompt_tokens=args.prompt_tokens,
                        decode_tokens=args.decode_tokens,
                    ),
                }
            )
            rows.append(
                {
                    "scenario": "distinct_prompts",
                    **_measure_width(
                        adapter,
                        distinct_prompts[:width],
                        prompt_tokens=args.prompt_tokens,
                        decode_tokens=args.decode_tokens,
                    ),
                }
            )
        return {
            "schema": "hipengine.nemochonk.mtp_serving_evidence.v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "host": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
            "model_path": str(model_path),
            "backend": args.backend,
            "context_length": args.context_length,
            "capacity": args.capacity,
            "prompt_tokens": args.prompt_tokens,
            "decode_tokens": args.decode_tokens,
            "command": " ".join(
                [
                    "uv",
                    "run",
                    "python",
                    "scripts/nemochonk_mtp_serving_evidence.py",
                    *args.command_args,
                ]
            ),
            "rows": rows,
        }
    finally:
        adapter.close()
        generator.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="NemoChonk snapshot path (default: HF cache snapshot)")
    parser.add_argument("--backend", default="hip_gfx1151")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--output", help="write JSON evidence artifact to this path")
    return parser


def main() -> None:
    import sys

    args = _parser().parse_args()
    args.command_args = sys.argv[1:]
    result = run(args)
    payload = json.dumps(result, indent=2, sort_keys=False)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
