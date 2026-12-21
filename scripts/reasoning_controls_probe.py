#!/usr/bin/env python3
"""Live reasoning-control probe against any OpenAI-compatible chat server.

Sends one small battery (fact, arithmetic, code, tool call, JSON schema,
guided choice, multi-turn with prior reasoning) under each reasoning control
and records what the model
actually did: HTTP status and error field, completion and reasoning size,
whether the answer is right, whether the tool was called, and latency.

It talks HTTP only, so the same run works against ``hipengine serve``, a
llama.cpp server (``--jinja``) or Gufo on the same weights. Use it to check
that a mapping does what it claims: levels should order reasoning length,
an off control should give zero reasoning (or a 400 if the model has no off
mode), and no control should match the template default.

Greedy decoding; one request at a time. Example (gfx1151, Muse 1.5)::

    hipengine serve --model /models/gguf/.../Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \\
        --served-model-name muse --port 8711
    python3 scripts/reasoning_controls_probe.py --base-url http://127.0.0.1:8711 \\
        --model muse --levels low,medium,high,xhigh --out /tmp/muse15-probe.json

Answer checks are string heuristics, not a quality gate. Reasoning size is
reported in characters of ``reasoning_content``, because servers do not all
fill ``usage.completion_tokens_details.reasoning_tokens``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

def _json_capital(content: str) -> str | None:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return str(value.get("capital", "")).strip().lower() if isinstance(value, dict) else None


BATTERY: dict[str, dict[str, Any]] = {
    "fact": {
        "messages": [{"role": "user", "content": "What is the capital of Australia? Answer in one sentence."}],
        "expect": lambda content, calls: "canberra" in content.lower(),
    },
    "arith": {
        "messages": [{"role": "user", "content": "A shop sells pens at 3 for $4. How much do 27 pens cost? Give just the amount."}],
        "expect": lambda content, calls: "36" in content,
    },
    "code": {
        "messages": [{"role": "user", "content": "Write a Python function is_palindrome(s) that ignores case and non-alphanumerics. Code only."}],
        "expect": lambda content, calls: "def is_palindrome" in content,
    },
    "tool": {
        "messages": [{"role": "user", "content": "What's the weather in Osaka right now?"}],
        "tools": [_WEATHER_TOOL],
        "expect": lambda content, calls: any(
            call.get("name") == "get_weather" and "osaka" in str(call.get("arguments", "")).lower()
            for call in calls
        ),
    },
    # Constrained output: the reasoning phase must close before the
    # constrained answer (grammar models) or the instructions must still
    # reach the prompt (prompt-only models).
    "json": {
        "messages": [{"role": "user", "content": "Give the capital of Japan and its population in millions as JSON."}],
        "request": {"response_format": {"type": "json_schema", "json_schema": {
            "name": "city", "schema": {
                "type": "object",
                "properties": {"capital": {"type": "string"}, "population_millions": {"type": "number"}},
                "required": ["capital", "population_millions"],
            },
        }}},
        "expect": lambda content, calls: _json_capital(content) == "tokyo",
    },
    "choice": {
        "messages": [{"role": "user", "content": "Is 91 a prime number? Answer yes or no."}],
        "request": {"guided_choice": ["yes", "no"]},
        "expect": lambda content, calls: content.strip().lower() == "no",
    },
    "multiturn": {
        "messages": [
            {"role": "user", "content": "Pick a prime between 10 and 20."},
            {"role": "assistant", "reasoning_content": "Primes 11,13,17,19. Pick 13.", "content": "13"},
            {"role": "user", "content": "Now double it and add 1. Just the number."},
        ],
        "expect": lambda content, calls: "27" in content,
    },
}

# Request fragments for each control. "default" sends none.
_OFF_CONTROLS = {
    "off:enable_thinking": {"enable_thinking": False},
    "off:effort_none": {"reasoning_effort": "none"},
}


def _controls(levels: list[str], include_off: bool) -> dict[str, dict[str, Any]]:
    controls: dict[str, dict[str, Any]] = {"default": {}}
    for level in levels:
        controls[f"effort:{level}"] = {"reasoning_effort": level}
    if include_off:
        controls.update(_OFF_CONTROLS)
    return controls


def _post(url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any], float]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response), time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        try:
            payload = json.load(exc)
        except ValueError:
            payload = {}
        return exc.code, payload, time.perf_counter() - started


def _row(control: str, prompt: str, status: int, payload: dict[str, Any], seconds: float) -> dict[str, Any]:
    row: dict[str, Any] = {"control": control, "prompt": prompt, "status": status, "seconds": round(seconds, 2)}
    if status != 200:
        error = payload.get("error") or {}
        row.update(error_param=error.get("param"), error=str(error.get("message", ""))[:200])
        return row
    choice = payload["choices"][0]
    message = choice.get("message") or {}
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    calls = [call.get("function", {}) for call in message.get("tool_calls") or []]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    row.update(
        finish=choice.get("finish_reason"),
        completion_tokens=usage.get("completion_tokens"),
        reasoning_tokens=details.get("reasoning_tokens"),
        reasoning_chars=len(reasoning),
        content=content[:300],
        tool_calls=[{"name": c.get("name"), "arguments": c.get("arguments")} for c in calls],
        correct=bool(BATTERY[prompt]["expect"](content, calls)),
    )
    return row


def _summary(rows: list[dict[str, Any]], controls: list[str]) -> list[str]:
    lines = [f"{'control':22} {'status':8} {'reasoning chars (median)':>24} {'correct':>8} {'median s':>9}"]
    medians: dict[str, float] = {}
    for control in controls:
        subset = [row for row in rows if row["control"] == control]
        statuses = sorted({row["status"] for row in subset})
        ok = [row for row in subset if row["status"] == 200]
        if ok:
            medians[control] = statistics.median(row["reasoning_chars"] for row in ok)
            correct = sum(row["correct"] for row in ok)
            lines.append(
                f"{control:22} {str(statuses):8} {medians[control]:>24.0f} "
                f"{correct:>5}/{len(ok):<2} {statistics.median(r['seconds'] for r in ok):>9.1f}"
            )
        else:
            params = sorted({str(row.get('error_param')) for row in subset})
            lines.append(f"{control:22} {str(statuses):8} {'-':>24} {'-':>8} {'-':>9}  param={params}")
    level_medians = [(c, medians[c]) for c in controls if c.startswith("effort:") and c in medians]
    if any(b[1] < a[1] for a, b in zip(level_medians, level_medians[1:])):
        lines.append("WARNING: reasoning length does not rise with the requested level order")
    for control in controls:
        if control.startswith("off:") and medians.get(control, 0) > 0:
            lines.append(f"WARNING: {control} returned 200 but the model still reasoned")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--levels", default="low,medium,high,xhigh",
                        help="comma-separated reasoning_effort values, lowest first")
    parser.add_argument("--no-off", action="store_true", help="skip the off controls")
    parser.add_argument("--prompts", default=",".join(BATTERY), help="comma-separated battery subset")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--engine-label", default="hipengine", help="recorded in the artifact")
    parser.add_argument("--out", type=Path, help="write all rows as JSON")
    args = parser.parse_args(argv)

    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    levels = [level for level in args.levels.split(",") if level]
    controls = _controls(levels, include_off=not args.no_off)
    prompts = [name for name in args.prompts.split(",") if name]
    rows: list[dict[str, Any]] = []
    for control, fragment in controls.items():
        for prompt in prompts:
            case = BATTERY[prompt]
            body: dict[str, Any] = {
                "model": args.model,
                "messages": case["messages"],
                "temperature": 0,
                "max_tokens": args.max_tokens,
                **fragment,
            }
            if "tools" in case:
                body["tools"] = case["tools"]
            body.update(case.get("request", {}))
            row = _row(control, prompt, *_post(url, body, args.timeout))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    print()
    print("\n".join(_summary(rows, list(controls))))
    if args.out:
        args.out.write_text(json.dumps(
            {"engine": args.engine_label, "model": args.model, "base_url": args.base_url,
             "max_tokens": args.max_tokens, "rows": rows},
            indent=1, ensure_ascii=False,
        ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
