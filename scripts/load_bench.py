#!/usr/bin/env python3
"""Speed of an OpenAI-compatible server with 1 to N requests in flight, the same way for every engine.

Three patterns:

- ``steady`` keeps N requests in flight, each new one with the next prompt, and counts what arrives in
  a window. This is what a busy server delivers. The window opens when each of the first N, whose answers
  have different lengths, has ended. A faster server gets further in the same order of prompts.
- ``wave`` sends N at once and waits for all. Batches shrink at its end, and prompts are read together.
  ``all_answering_tokens_per_second`` is the speed while all N get text, without prompts or the end.
- ``agent`` replays a recorded coding session N times side by side, each turn with the whole history.

Prompts come from ``benchmarks/prompts/load-v1.json``. Each one starts with its number, so no two are
the same and no cache answers for them. Arms are fields that go into every request body; the arms of
one cell run right after each other on the same server.

    python3 scripts/load_bench.py --output out.json \\
        --start "python3 -m hipengine.cli serve --model MODEL --port 8123 --max-active-requests 16" \\
        --url http://127.0.0.1:8123 --arm 'default={}' --arm 'plain={"speculative_mtp": false}'

Tokens are the server's own count (``usage``). An answer that crosses an edge of the window counts for it
with the share of its characters that arrived inside, as servers send several tokens at once. An answer
without its end (a finish reason, the count and ``[DONE]``) stops the run.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import http.client
import itertools
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.parse
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROMPTS = ROOT / "benchmarks/prompts/load-v1.json"
SESSION = ROOT / "benchmarks/prompts/agentic-session-replay-v1.json"
KINDS = ("prose", "code", "edit", "doc")
FINISHED = {"stop", "length", "tool_calls"}


class Stopped(Exception):
    """The run is over and nobody waits for this answer."""


class Client:
    def __init__(self, url: str, *, model: str | None = None, timeout: float = 600.0) -> None:
        parts = urllib.parse.urlsplit(url)
        self.host, self.port, self.timeout = parts.hostname, parts.port or 80, timeout
        self.path = parts.path.rstrip("/") + "/v1"
        self.model = model

    def _connect(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def find_model(self) -> str:
        connection = self._connect()
        connection.request("GET", self.path + "/models")
        models = json.loads(connection.getresponse().read())["data"]
        connection.close()
        self.model = self.model or models[0]["id"]
        return self.model

    def chat(self, body: dict[str, Any], *, stop: threading.Event | None = None) -> dict[str, Any]:
        """Stream one answer. ``marks`` holds when text arrived and how much there was by then."""

        connection = self._connect()
        start = time.perf_counter()
        try:
            connection.request("POST", self.path + "/chat/completions", json.dumps(
                {"model": self.model, "stream": True, "stream_options": {"include_usage": True}, **body}),
                {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read()[:300]!r}")
            marks, text, tools, usage, finish = [], [], [], {}, None
            calls: dict[int, dict[str, str]] = {}
            size, done = 0, False
            for line in response:
                if stop is not None and stop.is_set():
                    raise Stopped
                done = done or line.startswith(b"data: [DONE]")
                if not line.startswith(b"data: ") or done:
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(str(event["error"])[:300])
                usage = event.get("usage") or usage
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    new = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                    call = "".join(json.dumps(item.get("function", {})) for item in delta.get("tool_calls") or ())
                    for item in delta.get("tool_calls") or ():
                        whole = calls.setdefault(item.get("index", 0), {"name": "", "arguments": ""})
                        for name in whole:
                            whole[name] += item.get("function", {}).get(name) or ""
                    finish = choice.get("finish_reason") or finish
                    if new or call:
                        size += len(new) + len(call)
                        text.append(new)
                        tools.append(call)
                        marks.append((time.perf_counter(), size))
        finally:
            connection.close()
        lacks = [name for name, there in (
            (f"a finish reason of a whole answer (got {finish!r})", finish in FINISHED),
            ("the server's count of tokens", isinstance(usage.get("completion_tokens"), int)), ("[DONE]", done)) if not there]
        if lacks:
            raise RuntimeError(f"an answer ended after {size} characters without {' and '.join(lacks)}")
        details = usage.get("completion_tokens_details") or {}
        words = "".join(text) + "".join(tools)
        return {
            "start": start, "end": time.perf_counter(), "marks": marks, "finish": finish, "text": words,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "tokens": usage["completion_tokens"],
            "tool_calls": list(calls.values()),
            "accepted_drafts": details.get("accepted_prediction_tokens"),
        }


def fits(call: dict[str, str], tools: list[dict[str, Any]]) -> bool:
    """Whether a tool call names one of ``tools`` and has all the arguments that it needs, and no others."""

    schema = next((tool["function"]["parameters"] for tool in tools if tool["function"]["name"] == call["name"]), None)
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except ValueError:
        return False
    return (schema is not None and isinstance(arguments, dict)
            and set(schema.get("required", ())) <= set(arguments) <= set(schema.get("properties", {})))


class Prompts:
    """Chat messages of one kind, or of all in turn, each with its own number in front."""

    def __init__(self, path: Path, kind: str) -> None:
        sets = json.loads(path.read_text())["prompts"]
        kinds = KINDS if kind == "mixed" else (kind,)
        self._order = [(f"{name}-{i % len(sets[name])}", sets[name][i % len(sets[name])]["text"])
                       for i in range(max(len(sets[name]) for name in kinds)) for name in kinds]
        self._numbers, self._lock = itertools.count(1), threading.Lock()

    def next(self, place: int, series: int) -> tuple[str, list[dict[str, str]]]:
        """The name of a prompt in the file, and its messages."""

        with self._lock:
            number = next(self._numbers)
        name, text = self._order[place % len(self._order)]
        return name, [{"role": "user", "content": f"Request {series}-{number}.\n\n{text}"}]

    def ask(self, client: Client, place: int, series: int, body: dict, **options: Any) -> dict[str, Any]:
        name, messages = self.next(place, series)
        return {**client.chat({"messages": messages, **body}, **options), "prompt": name}


def delivered(result: dict[str, Any], start: float, end: float) -> float:
    """Tokens of an answer whose text arrived between ``start`` and ``end``."""

    marks = result["marks"]
    if not marks:
        return 0.0
    whole = marks[-1][1]

    def by(moment: float) -> int:
        return max((size for at, size in marks if at <= moment), default=0)

    return result["tokens"] * (by(end) - by(start)) / whole


def spread(values: list[float], **shares: float) -> dict[str, float]:
    """The median, the value that each of ``shares`` of all values stays within, and the worst."""

    values = sorted(values)
    within = {name: values[max(0, math.ceil(share * len(values)) - 1)] for name, share in shares.items()}
    return {name: round(value, 3) for name, value in
            {"median": statistics.median(values), **within, "worst": values[-1]}.items()}


def summary(results: list[dict[str, Any]], *, start: float, end: float) -> dict[str, Any]:
    """The figures of one cell, from the answers that belong to it."""

    if not results:
        raise RuntimeError("no request was answered in this cell")
    # How long a request waits for its first token, once the server is as busy as it is going to be.
    first = [r["marks"][0][0] - r["start"] for r in results if r["marks"] and r["start"] >= start]
    first = first or [r["marks"][0][0] - r["start"] for r in results if r["marks"]] or [float("nan")]
    each = [(r["tokens"] - 1) / (r["marks"][-1][0] - r["marks"][0][0]) for r in results
            if len(r["marks"]) > 1 and r["tokens"] > 1]
    # The longest time without new text in each answer, as while the server reads the prompt of another request.
    gaps = [[b[0] - a[0] for a, b in zip(r["marks"], r["marks"][1:])] for r in results if len(r["marks"]) > 1]
    drafts = [r["accepted_drafts"] or 0 for r in results]
    # While every answer of a wave gets text: no prompt is read then, and the batch is whole.
    marked = [r["marks"] for r in results if r["marks"]]
    begun, over = max((m[0][0] for m in marked), default=0.0), min((m[-1][0] for m in marked), default=0.0)
    tokens = sum(r["tokens"] for r in results)
    return {
        "tokens_per_second": round(sum(delivered(r, start, end) for r in results) / (end - start), 2),
        "all_answering_tokens_per_second": round(sum(delivered(r, begun, over) for r in results) / (over - begun), 2)
        if over - begun > 0.25 else None,
        "seconds": round(end - start, 2), "requests": len(results),
        "first_token_s": spread(first, p90=0.9),
        "tokens_per_second_each": round(statistics.median(each), 2) if each else None,
        "longest_pause_s": spread([max(some) for some in gaps], p90=0.9) if gaps else None,
        "pause_s": spread([gap for some in gaps for gap in some], p95=0.95, p99=0.99) if gaps else None,
        "answer_s": round(statistics.median(r["end"] - r["start"] for r in results), 2),
        "prompt_tokens": round(statistics.fmean(r["prompt_tokens"] or 0 for r in results), 1),
        "cached_tokens": round(statistics.fmean(r["cached_tokens"] or 0 for r in results), 1),
        "answer_tokens": round(tokens / len(results), 1),
        "drafted_share": round(sum(drafts) / tokens, 3) if tokens and any(drafts) else 0.0,
        # Calls that an answer began, and those that are whole and fit their tool.
        "tool_calls": sum(len(r.get("tool_calls", ())) for r in results),
        "valid_tool_calls": sum(r.get("valid_tool_calls", 0) for r in results),
        "empty_answers": sum(not r["text"].strip() for r in results),
        # Text that says the same over and over packs to very little. Prose and code stay above 0.3.
        "least_packed_share": round(min(
            (len(zlib.compress(r["text"].encode())) / len(r["text"].encode()) for r in results if len(r["text"]) > 200),
            default=1.0), 2),
    }


def _together(jobs: list) -> list:
    """Run every job on its own thread. The first error ends the run."""

    results, errors = [None] * len(jobs), []

    def run(index: int) -> None:
        try:
            results[index] = jobs[index]()
        except Exception as error:  # noqa: BLE001 - raised again below, on the main thread
            errors.append(error)

    threads = [threading.Thread(target=run, args=(index,), daemon=True) for index in range(len(jobs))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


def steady(client: Client, prompts: Prompts, body: dict, *, requests: int, seconds: float, tokens: int,
           series: int) -> tuple[list[dict], float, float]:
    """Keep ``requests`` in flight. The window opens once each of the first ones has had its answer.

    The first ones get answers of different length, so that they do not end together. Answers that began
    before the window closed are read to their end, beside fresh requests that nobody reads.
    """

    places, lock, stop = itertools.count(), threading.Lock(), threading.Event()
    results, state = [], {"warm": 0, "open": None, "waiting": 0}

    def worker(index: int) -> None:
        for turn in itertools.count():
            with lock:
                closed = state["open"] is not None and time.perf_counter() > state["open"] + seconds
                counted = not closed
                state["waiting"] += counted
                place = next(places)
            if closed and state["waiting"] == 0:
                stop.set()
            limit = tokens if turn else max(16, tokens * (index + 1) // requests)
            try:
                result = prompts.ask(client, place, series, {"max_tokens": limit, **body}, stop=stop)
            except Stopped:
                return
            except Exception:
                stop.set()
                raise
            with lock:
                if turn == 0:
                    state["warm"] += 1
                    if state["warm"] == requests:
                        state["open"] = time.perf_counter()
                if counted:
                    results.append(result)
                    state["waiting"] -= 1
                    if state["open"] is not None and time.perf_counter() > state["open"] + seconds and not state["waiting"]:
                        stop.set()
            if stop.is_set():
                return

    _together([lambda index=index: worker(index) for index in range(requests)])
    start = state["open"]
    return [r for r in results if r["end"] > start], start, start + seconds


def wave(client: Client, prompts: Prompts, body: dict, *, requests: int, tokens: int,
         series: int) -> tuple[list[dict], float, float]:
    results = _together([lambda place=place: prompts.ask(client, place, series, {"max_tokens": tokens, **body})
                         for place in range(requests)])
    return results, min(r["start"] for r in results), max(r["end"] for r in results)


def session_tools(fixture: Any) -> list[dict[str, Any]]:
    """The tools of a recorded session, with the arguments of the recorded calls.

    The recording has names only. A grammar would then allow nothing but calls without arguments.
    """

    from hipengine.benchmark.session_replay import build_session_replay_tools

    kinds = {str: "string", bool: "boolean", int: "integer", float: "number", list: "array", dict: "object"}
    calls: dict[str, list[dict]] = {}
    for workload in fixture.workloads.values():
        for call in (call["function"] for entry in workload["entries"] for call in entry.get("tool_calls") or ()):
            arguments = call["arguments"]
            calls.setdefault(call["name"], []).append(json.loads(arguments) if isinstance(arguments, str) else arguments)
    tools = build_session_replay_tools(fixture)
    for tool in tools:
        function = tool["function"]
        function.pop("strict", None)  # Not every engine knows it.
        used = calls.get(function["name"], [])
        properties = {name: {"type": kinds[type(value)]} for call in used for name, value in call.items()}
        function["parameters"] = {"type": "object", "properties": properties,
                                  "required": [name for name in properties if all(name in call for call in used)]}
    return tools


def recorded_session() -> tuple[list[dict[str, Any]], Callable[[int, str], list[dict[str, Any]]]]:
    """The tools of the recorded session, and its messages up to a turn for a session of that name."""

    from hipengine.benchmark.session_replay import build_session_replay_turn_messages, load_session_replay_fixture

    fixture = load_session_replay_fixture(SESSION)
    policy = json.loads(SESSION.read_text())["workloads"][0]["system_prompt"]
    return session_tools(fixture), lambda turn, name: build_session_replay_turn_messages(
        fixture, "session-tail", turn_index=turn, system_policy=f"Session {name}.\n{policy}")


def inputs(pattern: str, turns: int) -> dict[str, Any]:
    """What the requests are made of. The hashes cover what is sent, so they change with the code that builds it."""

    def digest(data: bytes | list) -> str:
        return hashlib.sha256(data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()).hexdigest()

    if pattern != "agent":
        return {"file": PROMPTS.name, "sha256": digest(PROMPTS.read_bytes())}
    tools, messages = recorded_session()
    return {"file": SESSION.name, "sha256": digest(SESSION.read_bytes()), "tools": len(tools), "tools_sha256": digest(tools),
            "turns": turns, "messages_sha256": digest([messages(turn, "0-0") for turn in range(turns)])}


def agent(client: Client, body: dict, *, requests: int, turns: int, tokens: int,
          series: int) -> tuple[list[dict], float, float]:
    """``requests`` copies of the recorded session side by side. A server may keep each one's history."""

    tools, messages = recorded_session()

    def ask(index: int, turn: int) -> dict:
        result = client.chat({"messages": messages(turn, f"{series}-{index}"), "tools": tools, "max_tokens": tokens, **body})
        return {**result, "prompt": f"session-{index}-turn-{turn}",
                "valid_tool_calls": sum(fits(call, tools) for call in result["tool_calls"])}

    def session(index: int) -> list[dict]:
        return [ask(index, turn) for turn in range(turns)]

    results = [r for some in _together([lambda i=i: session(i) for i in range(requests)]) for r in some]
    return results, min(r["start"] for r in results), max(r["end"] for r in results)


def wait_until_up(client: Client, process: subprocess.Popen | None, *, timeout: float) -> None:
    end = time.monotonic() + timeout
    while True:
        try:
            client.find_model()
            return
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError) as error:
            if process is not None and process.poll() is not None:
                raise SystemExit(f"the server ended with {process.returncode}") from error
            if time.monotonic() > end:
                raise SystemExit(f"no server at {client.host}:{client.port}: {error}") from error
            time.sleep(0.5)


def commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False).stdout.strip()

    return git("rev-parse", "HEAD") + ("+changes" if git("status", "--porcelain", "--untracked-files=no") else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="Server to measure, without /v1.")
    parser.add_argument("--start", help="Command that starts this server. It is stopped at the end.")
    parser.add_argument("--start-timeout", type=float, default=600.0)
    parser.add_argument("--server-log", default="/dev/null")
    parser.add_argument("--engine", default="hipengine", help="Name for the report.")
    parser.add_argument("--model", help="Model name in requests. Default: the first that the server lists.")
    parser.add_argument("--arm", action="append", metavar="NAME=JSON", help="Fields for every request of this arm.")
    parser.add_argument("--pattern", choices=("steady", "wave", "agent"), default="steady")
    parser.add_argument("--kinds", default="prose,code,edit,doc,mixed",
                        help=f"Of {', '.join(KINDS)} and mixed. Only doc has prompts of more than 2,048 tokens.")
    parser.add_argument("--requests", default="1,2,4,8,16", help="Requests in flight.")
    parser.add_argument("--seconds", type=float, default=12.0, help="Window of a steady cell, at least 3 s per request.")
    parser.add_argument("--tokens", type=int, default=192, help="Longest answer.")
    parser.add_argument("--turns", type=int, default=8, help="Turns of the agent session.")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--series", type=int, default=1, help="Number in front of the prompts. Another one is new to a cache.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    arms = {}
    for item in args.arm or ["default={}"]:
        name, _, fields = item.partition("=")
        arms[name] = json.loads(fields)
    widths = [int(value) for value in args.requests.split(",")]
    kinds = ["session"] if args.pattern == "agent" else args.kinds.split(",")
    base = {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    client, process = Client(args.url, model=args.model), None
    if args.start:
        with open(args.server_log, "w") as log:
            process = subprocess.Popen(shlex.split(args.start), stdout=log, stderr=subprocess.STDOUT)
    report = {
        "kind": "hipengine_load_bench", "schema_version": 3, "engine": args.engine, "pattern": args.pattern,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": commit(),
        "command": shlex.join(sys.argv).replace(str(Path.home()), "~"), "server": args.start, "arms": arms, "request": base,
        "tokens": args.tokens, "inputs": inputs(args.pattern, args.turns), "cells": [],
    }
    try:
        wait_until_up(client, process, timeout=args.start_timeout)
        report["model"] = client.model
        series = itertools.count(args.series * 1000)
        for body in arms.values():  # Kernels and recordings of every width, on prompts that are not in the report.
            for width in widths:
                wave(client, Prompts(PROMPTS, "mixed"), {**base, **body}, requests=width, tokens=32, series=next(series))
        for turn, kind, width in itertools.product(range(args.repeat), kinds, widths):
            names = list(arms) if turn % 2 == 0 else list(arms)[::-1]
            for name in names:
                body, common = {**base, **arms[name]}, {"requests": width, "tokens": args.tokens, "series": next(series)}
                if args.pattern == "agent":
                    cell = agent(client, body, turns=args.turns, **common)
                elif args.pattern == "wave":
                    cell = wave(client, Prompts(PROMPTS, kind), body, **common)
                else:
                    cell = steady(client, Prompts(PROMPTS, kind), body, seconds=max(args.seconds, 3.0 * width), **common)
                results, start, end = cell
                figures = summary(results, start=start, end=end)
                report["cells"].append({"arm": name, "kind": kind, "in_flight": width, "run": turn, **figures, "answers": [
                    {"prompt": r["prompt"], "tokens": r["tokens"], "prompt_tokens": r["prompt_tokens"],
                     "cached_tokens": r["cached_tokens"], "finish": r["finish"],
                     "accepted_drafts": r["accepted_drafts"], "tool_calls": [call["name"] for call in r["tool_calls"]], "start": round(r["start"] - start, 3),
                     "first": round(r["marks"][0][0] - start, 3) if r["marks"] else None, "end": round(r["end"] - start, 3),
                     "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()[:16]} for r in results]})
                print(f"{args.engine} {name:10} {kind:7} x{width:<3} {figures['tokens_per_second']:7.1f} tok/s"
                      f"  all answering {figures['all_answering_tokens_per_second'] or 0:6.1f}"
                      f"  each {figures['tokens_per_second_each'] or 0:6.1f}  first token {figures['first_token_s']['median']:6.2f} s"
                      f" (worst {figures['first_token_s']['worst']:.2f})"
                      f"  pause {(figures['longest_pause_s'] or {}).get('median', 0):.2f} s  drafts {figures['drafted_share']:.0%}"
                      f"  {figures['requests']} answers of {figures['answer_tokens']:.0f} tokens"
                      + (f"  {figures['valid_tool_calls']} of {figures['tool_calls']} tool calls fit" if args.pattern == "agent" else "")
                      + (f"  {figures['empty_answers']} EMPTY" if figures["empty_answers"] else ""), flush=True)
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(60)
            except subprocess.TimeoutExpired:
                process.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
