"""Count one run, or hold a candidate against a reference."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from hipengine.benchmark.evals import speed
from hipengine.benchmark.evals.types import EvalError
from hipengine.benchmark.paired_task_eval import compare_task_eval, wilson_interval

KIND = "hipengine_task_evals"
SCHEMA_VERSION = 4
Records = Iterable[Mapping[str, Any]]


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


def _index(records: Records) -> dict:
    result = {}
    for record in records:
        key = record['task'], record['id']
        if key in result:
            raise EvalError(f'duplicate item {key}')
        result[key] = record
    return result


def _pairs(candidate: Records, reference: Records) -> list[dict]:
    left, right = _index(candidate), _index(reference)
    if not left or left.keys() != right.keys():
        raise EvalError("the runs do not cover the same items; finish both with the same tasks and limit")
    rows = []
    for key, mine in left.items():
        other = right[key]
        if mine["error"] is not None or other["error"] is not None:
            raise EvalError(f"{key[0]}/{key[1]} has no reply; start that run again to fill the gap")
        if mine["request_sha256"] != other["request_sha256"]:
            raise EvalError(f"{key[0]}/{key[1]} was asked differently in the two runs")
        rows.append({"id": "/".join(key), "task": key[0], "request": mine['request_sha256'],
                     **{f"{arm}_{name}": value for arm, record in (("candidate", mine), ("reference", other))
                        for name, value in (("pass", record["verdict"]["passed"]),
                                            ("tokens", record["reply"]["completion_tokens"]),
                                            ("seconds", record["reply"]["seconds"]))}})
    return rows


def _loss(rows: list[dict]) -> dict:
    loss = sum(row['reference_pass'] - row['candidate_pass'] for row in rows)
    return {'items': len(rows), 'net_loss': loss, 'allowed_loss': allowed_loss(len(rows))}


def _task_decision(samples: list[dict]) -> dict:
    items = sum(s['items'] for s in samples)
    loss = sum(s['net_loss'] for s in samples)
    limit = allowed_loss(items)
    decision = 'pass'
    if loss > limit:
        replicated = len(samples) == 2 and all(s['net_loss'] > s['allowed_loss'] for s in samples)
        decision = 'fail' if replicated or len(samples) == 3 else 'unclear'
    return {'items': items, 'net_loss': loss, 'allowed_loss': limit, 'samples': samples,
            'decision': decision, 'passed': decision == 'pass'}


def compare(candidate: Records, reference: Records, *, retest: tuple[Records, Records] | None = None,
            final: tuple[Records, Records] | None = None) -> dict[str, Any]:
    """Pool all paired items. Only an unresolved retest can take a final sample."""

    first = _pairs(candidate, reference)
    extra = _pairs(*retest) if retest is not None else []
    last = _pairs(*final) if final is not None else []
    if {r['task'] for r in extra + last} - {r['task'] for r in first}:
        raise EvalError('retest contains a task absent from the first run')
    for field in ('id', 'request'):
        seen = {row[field] for row in first}
        for row in extra + last:
            if row[field] in seen:
                raise EvalError('retest requires disjoint item IDs and requests')
            seen.add(row[field])
    rows = first + extra + last
    paired = compare_task_eval(rows, group_by='task')
    tasks = {}
    for name in paired['by_category']:
        samples = [_loss(group) for sample in (first, extra)
                   if (group := [row for row in sample if row['task'] == name])]
        if final_rows := [row for row in last if row['task'] == name]:
            if len(samples) != 2 or _task_decision(samples)['decision'] != 'unclear':
                raise EvalError(f'{name}: final sample requires an unclear two-sample result')
            samples.append(_loss(final_rows))
        tasks[name] = _task_decision(samples)
    decisions = {task['decision'] for task in tasks.values()}
    decision = next(d for d in ('fail', 'unclear', 'pass') if d in decisions)
    return {"kind": KIND + "_comparison", "schema_version": SCHEMA_VERSION,
            "passed": decision == 'pass', 'decision': decision, "tasks": tasks,
            "lost": [r["id"] for r in rows if r["reference_pass"] and not r["candidate_pass"]],
            "gained": [r["id"] for r in rows if r["candidate_pass"] and not r["reference_pass"]],
            "paired": paired}
