#!/usr/bin/env python3
"""Reproduce the gfx1151 prefill stall through a running ``hipengine serve``.

Sends short plain completions, one or four at a time, until one never returns.
See docs/reference/DEBUG-GFX1151-SERVING-STALL.md and
DEBUG-GFX1151-STALL.md for the server command, capture, and results.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

_TEXT = "The shelves in the old library held maps, letters and ledgers from every port. " * 4


def _ask(url: str, model: str, number: int, timeout: float) -> None:
    body = {
        "model": model, "prompt": f"Story {number}. {_TEXT}Then", "max_tokens": 2,
        "temperature": 0, "ignore_eos": True, "speculative_mtp": False,
    }
    request = urllib.request.Request(
        f"{url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--seconds", type=float, default=170.0)
    parser.add_argument("--timeout", type=float, default=40.0, help="no answer for this long is a stall")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    widths, sent, started = random.Random(args.seed), 0, time.monotonic()
    while time.monotonic() - started < args.seconds:
        width = widths.choice((1, 1, 4))
        with ThreadPoolExecutor(width) as pool:
            futures = [
                pool.submit(_ask, args.url, args.model, sent + i, args.timeout) for i in range(width)
            ]
            sent += width
            try:
                for future in futures:
                    future.result()
            except TimeoutError:
                print(f"STALL after {sent} requests, {time.monotonic() - started - args.timeout:.0f} s")
                return 1
    print(f"CLEAN {sent} requests, {args.seconds:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
