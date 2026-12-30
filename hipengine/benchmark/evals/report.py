"""Count one run, or hold a candidate against a reference."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from hipengine.benchmark.evals import speed
from hipengine.benchmark.evals.types import EvalError
from hipengine.benchmark.paired_task_eval import compare_task_eval, wilson_interval

KIND = "hipengine_task_evals"
SCHEMA_VERSION = 3


def allowed_loss(items: int) -> int:
    """docs/EXECUTION-PROFILES.md section 4.2: one item or 2%, whichever is larger."""

    return max(1, items * 2 // 100)


def summarize(records: Iterable[Mapping[str, Any]], power: Iterable[Mapping[str, float]] = ()) -> dict[str, Any]:
    tasks: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        tasks.setdefault(record["task"], []).append(record)
    return {"kind": KIND, "schema_version": SCHEMA_VERSION,
            "complete": all(r["error"] is None for rows in tasks.values() for r in rows),
            "speed": speed.measure([row for rows in tasks.values() for row in rows], power),
            "tasks": {name: {**_count(rows), "speed": speed.measure(rows, power)} for name, rows in tasks.items()}}


def _count(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row["error"] is None]
    passed = sum(row["verdict"]["passed"] for row in scored)
    categories: dict[str, list[int]] = {}
    for row in scored:
        bucket = categories.setdefault(row["category"], [0, 0])
        bucket[0] += row["verdict"]["passed"]
        bucket[1] += 1
    return {"items": len(rows), "errors": len(rows) - len(scored), "passed": passed,
            "pass_rate": passed / len(scored) if scored else None,
            "ci95": list(wilson_interval(passed, len(scored))) if scored else None,
            "failures": dict(Counter(r["verdict"]["reason"] for r in scored if not r["verdict"]["passed"])),
            "by_category": {name: {"passed": p, "items": n} for name, (p, n) in sorted(categories.items())}}


def compare(candidate: Iterable[Mapping[str, Any]], reference: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Pair two complete runs of identical requests and apply the task limits."""

    left = {(r["task"], r["id"]): r for r in candidate}
    right = {(r["task"], r["id"]): r for r in reference}
    if not left or left.keys() != right.keys():
        raise EvalError("the runs do not cover the same items; finish both with the same tasks and limit")
    rows = []
    for key, mine in left.items():
        other = right[key]
        if mine["error"] is not None or other["error"] is not None:
            raise EvalError(f"{key[0]}/{key[1]} has no reply; start that run again to fill the gap")
        if mine["request_sha256"] != other["request_sha256"]:
            raise EvalError(f"{key[0]}/{key[1]} was asked differently in the two runs")
        rows.append({"id": "/".join(key), "task": key[0],
                     **{f"{arm}_{name}": value for arm, record in (("candidate", mine), ("reference", other))
                        for name, value in (("pass", record["verdict"]["passed"]),
                                            ("tokens", record["reply"]["completion_tokens"]),
                                            ("seconds", record["reply"]["seconds"]))}})
    paired = compare_task_eval(rows, group_by="task")
    tasks = {}
    for name, group in paired["by_category"].items():
        stats = group["paired"]
        loss = stats["reference_only_pass"] - stats["candidate_only_pass"]
        tasks[name] = {"items": stats["n"], "net_loss": loss, "allowed_loss": allowed_loss(stats["n"]),
                       "passed": loss <= allowed_loss(stats["n"])}
    return {"kind": KIND + "_comparison", "schema_version": SCHEMA_VERSION,
            "passed": all(task["passed"] for task in tasks.values()), "tasks": tasks,
            "lost": [r["id"] for r in rows if r["reference_pass"] and not r["candidate_pass"]],
            "gained": [r["id"] for r in rows if r["candidate_pass"] and not r["reference_pass"]],
            "paired": paired}
