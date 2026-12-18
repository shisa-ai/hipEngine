#!/usr/bin/env python3
"""Real-checkpoint NemoChonk long-context qualification checks.

Covers scheduler prefill chunk-size equivalence, paged KV pool pressure
eviction, and prefix TTL expiry at explicit context lengths.  Long-generation
throughput/parity is measured separately by ``scripts/nemochonk_bench.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.nemochonk import NemochonkGenerator
from hipengine.generation.registry import GenerationRequest
from hipengine.loading.safetensors import load_weight_index
from hipengine.models.nemochonk import NEMOCHONK
from hipengine.runtime.nemochonk_device import NemochonkBatchSegment

_PROMPT_TEXT = (
    "The capital of France is Paris. In the beginning, the universe was small "
    "and dense. Write a Python function to sort a list of integers. "
    "Photosynthesis converts sunlight into chemical energy in plants. "
    "A train leaves Paris at noon for Lyon. The Roman Empire lasted many "
    "centuries. Sourdough bread needs flour, water and salt. "
    "東京は日本の首都であり、多くの歴史的な建物があります。 "
)


def _default_model_path() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = hf_home / "hub" / "models--mistralai--NemoChonk-Nano-95B-A7B-Preview" / "snapshots"
    if not root.is_dir():
        return None
    candidates = [path for path in root.iterdir() if path.is_dir()]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _load_generator(model_path: Path, context_length: int) -> NemochonkGenerator:
    index = load_weight_index(model_path)
    generator = NemochonkGenerator(
        model_path=model_path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=context_length,
    )
    generator._prefix_cache_mode = "radix"
    return generator


def _make_prompt(generator: NemochonkGenerator, length: int) -> tuple[int, ...]:
    base = tuple(
        int(token) for token in generator.tokenizer.encode_special(_PROMPT_TEXT)
    )
    if not base:
        raise RuntimeError("prompt tokenization produced no tokens")
    repeats = (length + len(base) - 1) // len(base)
    return (base * repeats)[:length]


def _wait(adapter: SubmitPollTextGenerator, submission: Any) -> Any:
    ticks = 0
    while not adapter.generation_complete(submission):
        adapter.poll(max_ticks=1)
        ticks += 1
        if ticks > 4000:
            raise RuntimeError("NemoChonk long-context request stalled")
    return adapter.take_result(submission)[0]


def run_chunk_equivalence(
    model_path: Path,
    *,
    context_length: int = 8192,
) -> dict[str, Any]:
    generator = _load_generator(model_path, context_length)
    adapter = SubmitPollTextGenerator(
        generator,
        capacity=1,
        config=EngineLoopConfig(
            max_active_requests=1,
            max_prefill_chunk_tokens=512,
            prefill_decode_policy="protect_ttft",
            prefix_cache="off",
        ),
    )
    device = adapter._runner._device_runner
    original = device.forward_batch
    state: dict[str, Any] = {"prompt_len": 0, "schedule": [], "logits": []}

    def wrapped(
        segments,
        *,
        all_logits=False,
        compute_logits=True,
        hidden_dst=0,
        **kwargs,
    ):
        prompt_len = int(state["prompt_len"])
        call = [
            (int(segment.slot), int(segment.start_pos), len(segment.token_ids))
            for segment in segments
        ]
        prefill_call = any(int(segment.start_pos) < prompt_len for segment in segments)
        result = original(
            segments,
            all_logits=all_logits,
            compute_logits=compute_logits,
            hidden_dst=hidden_dst,
            **kwargs,
        )
        if prefill_call:
            state["schedule"].extend(call)
        logits_ptr, _hidden = result
        if prefill_call and compute_logits and logits_ptr and not state["logits"]:
            state["logits"].append(device.copy_logits_row(logits_ptr, 0, 1).copy())
        return result

    device.forward_batch = wrapped
    try:
        cases = (
            (2048, (512, 300, 256, 128)),
            (4096, (512, 300, 256, 128)),
            (8184, (512, 300)),
        )
        results = []
        for prompt_length, chunk_sizes in cases:
            prompt = _make_prompt(generator, prompt_length)
            baseline = None
            rows = []
            for chunk_size in chunk_sizes:
                adapter._loop.prefill_chunk_size = int(chunk_size)
                adapter._prefill_chunk_size = int(chunk_size)
                state["prompt_len"] = prompt_length
                state["schedule"] = []
                state["logits"] = []
                request = GenerationRequest(
                    prompts=(prompt,),
                    max_tokens=4,
                    temperature=0.0,
                    top_p=1.0,
                    ignore_eos=True,
                )
                output = _wait(adapter, adapter.submit_detailed(request))
                if not state["logits"]:
                    raise RuntimeError("chunk case did not capture prefill logits")
                outcome = {
                    "chunk_size": int(chunk_size),
                    "generated_token_ids": list(output.generated_token_ids),
                    "prefill_schedule": list(state["schedule"]),
                    "prefill_logits": state["logits"][0],
                }
                if baseline is None:
                    baseline = outcome
                    rows.append(
                        {
                            "chunk_size": chunk_size,
                            "tokens": outcome["generated_token_ids"],
                            "logits_bitwise_equal": True,
                            "schedule": outcome["prefill_schedule"],
                        }
                    )
                    continue
                logits_equal = bool(
                    np.array_equal(
                        outcome["prefill_logits"], baseline["prefill_logits"]
                    )
                )
                tokens_equal = (
                    outcome["generated_token_ids"] == baseline["generated_token_ids"]
                )
                schedule_equal = (
                    outcome["prefill_schedule"] == baseline["prefill_schedule"]
                )
                max_abs = float(
                    np.max(
                        np.abs(
                            outcome["prefill_logits"].astype(np.float32)
                            - baseline["prefill_logits"].astype(np.float32)
                        )
                    )
                )
                rows.append(
                    {
                        "chunk_size": chunk_size,
                        "tokens": outcome["generated_token_ids"],
                        "logits_bitwise_equal": logits_equal,
                        "tokens_equal": tokens_equal,
                        "schedule_equal": schedule_equal,
                        "max_abs_logit_diff": max_abs,
                    }
                )
            results.append(
                {
                    "prompt_tokens": prompt_length,
                    "rows": rows,
                    "all_equal": all(
                        row.get("logits_bitwise_equal", False)
                        and row.get("tokens_equal", True)
                        and row.get("schedule_equal", True)
                        for row in rows
                    ),
                }
            )
        return {
            "context_length": context_length,
            "cases": results,
            "all_equal": all(case["all_equal"] for case in results),
        }
    finally:
        device.forward_batch = original
        adapter.close()


def run_paged_pressure(
    model_path: Path,
    *,
    context_length: int,
) -> dict[str, Any]:
    generator = _load_generator(model_path, context_length)
    try:
        device = generator._ensure_runner()
        device.clear_prefix_checkpoint()
        prompt_prefix = _make_prompt(generator, 512)
        device.forward_batch(
            [NemochonkBatchSegment(0, prompt_prefix, 0)],
            compute_logits=False,
        )
        entry = device.save_prefix_tokens(
            prompt_prefix, len(prompt_prefix), slot=0
        )
        if entry is None:
            raise RuntimeError("prefix checkpoint was not saved")
        prefix_pages = len(entry.pages)
        device.reset_slot(0)
        used_after_prefix = device.kv_store.used_pages
        prompt_full = _make_prompt(generator, context_length)
        max_tokens = device.max_tokens
        logits_ptr = 0
        for start in range(0, len(prompt_full), max_tokens):
            part = prompt_full[start : start + max_tokens]
            is_last = start + len(part) == len(prompt_full)
            logits_ptr, _ = device.forward_batch(
                [NemochonkBatchSegment(0, part, start)],
                compute_logits=is_last,
            )
        if not logits_ptr:
            raise RuntimeError("full-context prefill returned no logits")
        used_after_full = device.kv_store.used_pages
        free_after_full = device.kv_store.free_page_count
        entries_after_full = device.prefix_cache_observability()["entries"]
        max_pages = (context_length + device.kv_page_size - 1) // device.kv_page_size
        device.reset_slot(0)
        used_after_reset = device.kv_store.used_pages
        return {
            "context_length": context_length,
            "kv_page_size": device.kv_page_size,
            "max_pages_per_slot": max_pages,
            "pool_pages": device.kv_store.pool_pages,
            "prefix_pages": prefix_pages,
            "used_after_prefix": used_after_prefix,
            "used_after_full_prefill": used_after_full,
            "free_after_full_prefill": free_after_full,
            "entries_after_full_prefill": entries_after_full,
            "used_after_reset": used_after_reset,
            "evicted_prefix_on_pressure": bool(entries_after_full == 0),
        }
    finally:
        generator.close()


def run_ttl_check(
    model_path: Path,
    *,
    context_length: int,
) -> dict[str, Any]:
    generator = _load_generator(model_path, context_length)
    try:
        adapter = SubmitPollTextGenerator(
            generator,
            capacity=1,
            config=EngineLoopConfig(
                max_active_requests=1,
                max_prefill_chunk_tokens=512,
                prefill_decode_policy="protect_ttft",
                prefix_cache="radix",
            ),
        )
        try:
            prompt = _make_prompt(generator, 512)
            extended = _make_prompt(generator, 520)
            later = _make_prompt(generator, 528)
            first = _wait(
                adapter,
                adapter.submit_detailed(
                    GenerationRequest(
                        prompts=(prompt,),
                        max_tokens=2,
                        temperature=0.0,
                        top_p=1.0,
                        ignore_eos=True,
                        resident_session_key="ttl-check",
                        resident_session_cache_action="append_all",
                    )
                ),
            )
            reused = _wait(
                adapter,
                adapter.submit_detailed(
                    GenerationRequest(
                        prompts=(extended,),
                        max_tokens=2,
                        temperature=0.0,
                        top_p=1.0,
                        ignore_eos=True,
                        resident_session_key="ttl-check",
                        resident_session_cache_action="append_all",
                    )
                ),
            )
            fresh_extended = _wait(
                adapter,
                adapter.submit_detailed(
                    GenerationRequest(
                        prompts=(extended,),
                        max_tokens=2,
                        temperature=0.0,
                        top_p=1.0,
                        ignore_eos=True,
                    )
                ),
            )
            device = adapter._runner._device_runner
            entries = list(device._prefix_entries)
            if not entries:
                raise RuntimeError("TTL check expected a retained prefix entry")
            entries[0].last_used = time.monotonic() - 10_000.0
            expired = _wait(
                adapter,
                adapter.submit_detailed(
                    GenerationRequest(
                        prompts=(later,),
                        max_tokens=2,
                        temperature=0.0,
                        top_p=1.0,
                        ignore_eos=True,
                        resident_session_key="ttl-check",
                        resident_session_cache_action="append_all",
                    )
                ),
            )
            fresh_later = _wait(
                adapter,
                adapter.submit_detailed(
                    GenerationRequest(
                        prompts=(later,),
                        max_tokens=2,
                        temperature=0.0,
                        top_p=1.0,
                        ignore_eos=True,
                    )
                ),
            )
            reused_cache = reused.telemetry.diagnostics["prefix_cache"]
            expired_cache = expired.telemetry.diagnostics["prefix_cache"]
            return {
                "context_length": context_length,
                "first_reused_tokens": first.telemetry.diagnostics["prefix_cache"].get(
                    "reused_tokens", 0
                ),
                "reused_tokens": reused_cache.get("reused_tokens", 0),
                "reused_matches_fresh": (
                    reused.generated_token_ids == fresh_extended.generated_token_ids
                ),
                "expired_reused_tokens": expired_cache.get("reused_tokens", 0),
                "expired_matches_fresh": (
                    expired.generated_token_ids == fresh_later.generated_token_ids
                ),
            }
        finally:
            adapter.close()
    finally:
        generator.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="NemoChonk snapshot path")
    parser.add_argument(
        "--check",
        choices=("all", "chunk", "paged", "ttl"),
        default="all",
    )
    parser.add_argument("--context-length", type=int, default=8192)
    args = parser.parse_args()
    model_path = Path(args.model).resolve() if args.model else _default_model_path()
    if model_path is None or not model_path.is_dir():
        raise SystemExit("NemoChonk snapshot not found; pass --model")
    result: dict[str, Any] = {
        "schema": "hipengine.nemochonk.long_context_qualify.v1",
    }
    if args.check in ("all", "chunk"):
        result["chunk_equivalence"] = run_chunk_equivalence(
            model_path, context_length=args.context_length
        )
    if args.check in ("all", "paged"):
        result["paged_pressure"] = run_paged_pressure(
            model_path, context_length=args.context_length
        )
    if args.check in ("all", "ttl"):
        result["ttl"] = run_ttl_check(model_path, context_length=args.context_length)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
