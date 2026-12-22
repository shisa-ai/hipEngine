#!/usr/bin/env python3
"""Check that greedy output does not depend on what the server ran before.

Drives a running ``hipengine serve`` over HTTP. It fingerprints a few probe
requests (token ids and logprobs up to an early stop), runs one history
request, and fingerprints the same probes again, for each history prompt. The
probe request never changes, so any change is a history-dependent result.
Every probe also records the physical KV pages it was given, which tells a
placement effect apart from state contamination.

``--max-tokens`` is the KV reservation of the probe. Placement depends on how
many pages a request reserves, not on how many it uses; the early stop keeps a
probe with a large reservation cheap. History requests only have to cross a
256-token boundary to leave a retained prefix source behind.

Exit status 0: every fingerprint is identical. 1: at least one changed.

    hipengine serve --model <gguf> --served-model-name m --port 8711
    python3 scripts/kv_history_determinism_probe.py --base-url http://127.0.0.1:8711 --model m
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    ROOT / "benchmarks/prompts/mtpbench-code-general-ja.jsonl",
    ROOT / "benchmarks/prompts/gdn-prefill-category-heldouts.jsonl",
)
DEFAULT_PROBES = "heldout_code_rate_limiter,code_lru_cache,general_en_plan"
DEFAULT_HISTORY = (
    "code_lru_cache,general_en_plan,mixed_ja_en_translate,"
    "heldout_code_rate_limiter,code_merge_intervals,general_ja_plan"
)


def load_prompts() -> dict[str, list[dict[str, Any]]]:
    prompts = {}
    for path in SUITES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                prompts[row["id"]] = row["messages"]
    return prompts


def _post(args, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    request = urllib.request.Request(
        f"{args.base_url}/v1/chat/completions",
        data=json.dumps({"model": args.model, "temperature": 0.0, **body}).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        payload = json.load(response)
    return payload, time.perf_counter() - started


def _runs(pages: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for page in pages:
        if runs and page == runs[-1][1] + 1:
            runs[-1][1] = page
        else:
            runs.append([page, page])
    return runs


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]


def _summary(payload: dict[str, Any], elapsed: float) -> dict[str, Any]:
    choice = payload["choices"][0]
    info = choice["hipengine"]
    ids = info["generated_token_ids"]
    diagnostics = info.get("diagnostics") or {}
    layout = diagnostics.get("kv_layout") or {}
    cache = diagnostics.get("prefix_cache") or {}
    return {
        "prompt_tokens": payload["usage"]["prompt_tokens"],
        "completion_tokens": len(ids),
        "token_sha256": _sha(ids),
        "finish": choice["finish_reason"],
        "page_runs": _runs(layout.get("request_block_ids") or []),
        "contiguous": layout.get("contiguous_in_backing"),
        "sampler_mode": (info.get("decode_state") or {}).get("sampler_mode"),
        "prefix_hit": cache.get("hit"),
        "prefix_fallback": cache.get("fallback_reason"),
        "cache_entries": cache.get("cache_resident_entries"),
        "cache_pages": cache.get("cache_resident_pages"),
        "prefill_ms": (info.get("timing") or {}).get("prefill_ms"),
        "seconds": round(elapsed, 3),
    }


def fingerprint(args, messages) -> dict[str, Any]:
    """Run one probe: the full reservation, but stop after a few tokens."""

    payload, elapsed = _post(args, {
        "messages": messages, "max_tokens": args.max_tokens, "stop": args.stop,
        "enable_thinking": False, "logprobs": True, "top_logprobs": 2,
    })
    choice = payload["choices"][0]
    result = _summary(payload, elapsed)
    result["token_ids"] = choice["hipengine"]["generated_token_ids"][:16]
    result["logprobs"] = [
        [item["token"], item["logprob"],
         item["top_logprobs"][0]["logprob"] - item["top_logprobs"][1]["logprob"]]
        for item in ((choice.get("logprobs") or {}).get("content") or [])[:16]
    ]
    return result


def complete(args, messages) -> dict[str, Any]:
    payload, elapsed = _post(args, {
        "messages": messages, "max_tokens": args.history_max_tokens, **args.request,
    })
    return _summary(payload, elapsed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8711")
    parser.add_argument("--model", required=True)
    parser.add_argument("--probes", default=DEFAULT_PROBES)
    parser.add_argument("--history", default=DEFAULT_HISTORY, help="Comma-separated prompt ids run between probes.")
    parser.add_argument("--history-max-tokens", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=8192, help="Reservation of each probe request.")
    parser.add_argument("--stop", nargs="+", default=["\n", " "], help="Stop strings that end a probe early.")
    parser.add_argument("--request-json", type=json.loads, default={}, dest="request",
                        help='Merged into every history request, e.g. \'{"enable_thinking": false}\'.')
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")

    prompts = load_prompts()
    probes = [item for item in args.probes.split(",") if item]
    history = [item for item in args.history.split(",") if item]
    baseline: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    changed = 0
    for index in range(len(history) + 1):
        step: dict[str, Any] = {"after": history[index - 1] if index else None}
        if index:
            step["history"] = complete(args, prompts[history[index - 1]])
        step["probes"] = {}
        for name in probes:
            got = fingerprint(args, prompts[name])
            reference = baseline.setdefault(name, got)
            same = (got["token_ids"], got["logprobs"]) == (reference["token_ids"], reference["logprobs"])
            changed += not same
            delta = None
            if got["logprobs"] and reference["logprobs"]:
                delta = got["logprobs"][0][1] - reference["logprobs"][0][1]
            step["probes"][name] = {"identical_to_first": same, "first_logprob_delta": delta, **got}
        steps.append(step)
        print(f"[{index}] after={step['after']} {step.get('history', '')}", flush=True)
        for name, item in step["probes"].items():
            print(f"    {'same   ' if item['identical_to_first'] else 'CHANGED'} {name} "
                  f"dlogprob={item['first_logprob_delta']} pages={item['page_runs']} "
                  f"cache={item['cache_entries']}/{item['cache_pages']}p prefill_ms={item['prefill_ms']}",
                  flush=True)
    report = {"kind": "hipengine_kv_history_determinism_probe", "args": {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }, "changed_fingerprints": changed, "steps": steps}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("changed fingerprints:", changed)
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
