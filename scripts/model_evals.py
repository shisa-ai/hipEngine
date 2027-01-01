#!/usr/bin/env python3
"""Judge-free task evals: tool calls, code, math, instructions (docs/reference/MODEL-EVALS.md).

    python scripts/model_evals.py run --base-url http://127.0.0.1:8000 --model NAME --output runs/production
    python scripts/model_evals.py compare --candidate runs/production --reference runs/strict

    python scripts/model_evals.py show runs/*

``run`` continues an interrupted run in the same directory. ``score`` judges
stored replies again. ``show`` puts any number of runs side by side. Exit status:
0 passed or complete, 1 confirmed or final pooled loss or missing replies, 2 cannot run or
compare, 3 unclear (needs independent evidence). Limited runs are screens.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hipengine.benchmark.evals import report, runner, speed  # noqa: E402
from hipengine.benchmark.evals.client import ChatClient  # noqa: E402
from hipengine.benchmark.evals.tasks import TASKS  # noqa: E402
from hipengine.benchmark.evals.types import EvalError  # noqa: E402
from hipengine.benchmark.provenance import collect_repo_state  # noqa: E402


def _run(args: argparse.Namespace) -> int:
    names = tuple(dict.fromkeys(args.tasks or TASKS))
    tasks = dict(TASKS)
    if args.items:
        if len(names) != 1:
            raise EvalError('--items requires one --tasks name')
        tasks[names[0]] = replace(tasks[names[0]], files=(args.items,))
    settings = runner.Settings(model=args.model, tasks=names, reasoning=args.reasoning,
                               max_tokens=args.max_tokens, limit=args.limit, concurrency=args.concurrency,
                               extra_body=args.extra_body)
    client = ChatClient(args.base_url, api_key=os.environ.get("OPENAI_API_KEY"), timeout_s=args.timeout)
    skipped = {name: reason for name in names if tasks[name].optional
               and (reason := runner.refusal(client, settings, tasks[name].load()[0]))}
    for name, reason in skipped.items():
        if args.tasks:
            raise EvalError(f"the server does not take the {name} task: {reason}")
        print(f"{name} left out, the server does not take it: {reason}", file=sys.stderr)
    settings = replace(settings, tasks=tuple(name for name in names if name not in skipped))
    details = {"base_url": args.base_url, "started_at": datetime.now(timezone.utc).isoformat(),
               "skipped": skipped, "runner": collect_repo_state(ROOT),
               'items_file': str(args.items.resolve()) if args.items else None,
               'expected': {name: [i.id for i in runner.spaced(tasks[name].load(), args.limit)]
                            for name in settings.tasks}}

    def progress(record: dict) -> None:
        outcome = record["error"] or (record["verdict"]["reason"] or "passed")
        print(f"{record['task']}/{record['id']}: {outcome}", file=sys.stderr, flush=True)

    records = runner.run(settings, [tasks[name] for name in settings.tasks], client, args.output,
                         details=details, progress=progress)
    return _finish(args.output, records)


def _score(args: argparse.Namespace) -> int:
    run = json.loads((args.output / 'run.json').read_text())
    tasks = TASKS.values()
    if path := run.get('items_file'):
        name, = run['settings']['tasks']
        task = replace(TASKS[name], files=(Path(path),))
        if task.data_sha256() != run['data_sha256'][name]:
            raise EvalError('custom items changed since this run')
        tasks = [task]
    records = runner.rescore(tasks, runner.load_records(args.output))
    runner.write_records(args.output, records)
    return _finish(args.output, records)


def _finish(output: Path, records: list[dict]) -> int:
    summary = report.summarize(records, runner.load_power(output))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, task in summary["tasks"].items():
        failures = ", ".join(f"{count} {reason}" for reason, count in task["failures"].items())
        errors = f", {task['errors']} without a reply" if task["errors"] else ""
        print(f"{name:13} {task['passed']:3} of {task['items']}{errors}" + (f"  ({failures})" if failures else ""))
        if len(task["by_category"]) > 1:
            print("    " + ", ".join(f"{kind} {n['passed']}/{n['items']}" for kind, n in task["by_category"].items()))
    print("\n" + speed.table({**{name: task["speed"] for name, task in summary["tasks"].items()},
                              "all": summary["speed"]}))
    return 0 if summary["complete"] else 1


def _describe(run: dict) -> str:
    """The served model, its quant and its execution profile, as far as the server names them."""

    model = run["server"].get("model")
    if not isinstance(model, dict):
        return ", ".join(filter(None, (run["settings"]["model"], run["server"].get("build_info"))))
    profile = model.get("execution_profile")
    names = (model.get("id"), model.get("quant"), profile.get("resolved") if isinstance(profile, dict) else profile)
    return ", ".join(name for name in names if name)


def _compare(args: argparse.Namespace) -> int:
    arms = {'candidate': args.candidate, 'reference': args.reference}
    if bool(args.retest_candidate) != bool(args.retest_reference):
        raise EvalError('provide both retest arms')
    if args.retest_candidate:
        arms.update(retest_candidate=args.retest_candidate, retest_reference=args.retest_reference)
    if args.final_candidate or args.final_reference:
        if not (args.retest_candidate and args.final_candidate and args.final_reference):
            raise EvalError('provide both retest arms and both final arms')
        arms.update(final_candidate=args.final_candidate, final_reference=args.final_reference)
    runs = {name: json.loads((path / 'run.json').read_text(encoding='utf-8')) for name, path in arms.items()}
    records = {name: runner.load_records(path) for name, path in arms.items()}
    screen = any(run['settings']['limit'] for run in runs.values())
    for name, run in runs.items():
        expected = run.get('expected')
        if expected is not None and {(t, i) for t, ids in expected.items() for i in ids} != {
                (r['task'], r['id']) for r in records[name]}:
            raise EvalError(f'{name} is incomplete; finish the run')
        if name.endswith('candidate') and run['data_sha256'] != runs[name.replace('candidate', 'reference')]['data_sha256']:
            raise EvalError('different task data in the two arms')
    def sample(stage):
        if stage + '_candidate' not in runs:
            return None
        if screen:
            raise EvalError('cannot adjudicate a limited run')
        for name in ('candidate', 'reference'):
            first, current = runs[name], runs[f'{stage}_{name}']
            for key, value in first['settings'].items():
                if key != 'tasks' and value != current['settings'][key]:
                    raise EvalError(f'{name} {stage} changed {key}')
            if first['server'] != current['server']:
                raise EvalError(f'{name} {stage} changed server identity')
        return records[stage + '_candidate'], records[stage + '_reference']

    result = report.compare(records['candidate'], records['reference'], retest=sample('retest'), final=sample('final'))
    result.update(runs=runs, screen_only=screen)
    result["speed"] = {name: speed.measure(records[name], runner.load_power(path))
                       for name, path in arms.items()}
    for name, run in result["runs"].items():
        print(f"{name}: {_describe(run)}")
    if screen:
        result.update(decision='screen', passed=False)
        print("limited run: a smoke test, not a gate result")
    for name, task in result["tasks"].items():
        print(f"{name:13} {task['decision']} net loss {task['net_loss']} of {task['items']}, "
              f"limit {task['allowed_loss']}")
    stats = result["paired"]["paired"]
    print(f"all tasks: {len(result['lost'])} lost, {len(result['gained'])} gained, "
          f"exact p = {stats['mcnemar_exact_p']:.3f}")
    for name in ("lost", "gained"):
        if result[name]:
            print(f"{name}: {' '.join(result[name])}")
    print("\n" + speed.table(result["speed"]))
    if len({run["settings"]["concurrency"] for run in result["runs"].values()}) > 1:
        print("different --concurrency: the speeds cannot be compared")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {'pass': 0, 'fail': 1, 'unclear': 3, 'screen': 3}[result['decision']]


def _show(args: argparse.Namespace) -> int:
    loaded = {path.name: runner.load_records(path) for path in args.runs}
    if len(loaded) < len(args.runs) or not all(loaded.values()):
        raise EvalError("every run needs its own directory name and at least one record")
    meta = {path.name: json.loads((path / "run.json").read_text(encoding="utf-8")) for path in args.runs}
    # A slow model may have done fewer items or no vision. Count what every run has.
    shared = set.intersection(*({(r["task"], r["id"]) for r in records} for records in loaded.values()))
    if not shared:
        raise EvalError("the runs have no item in common")
    summaries = {path.name: report.summarize([r for r in loaded[path.name] if (r["task"], r["id"]) in shared],
                                             runner.load_power(path)) for path in args.runs}
    for name, run in meta.items():
        print(f"{name}: {_describe(run)}, reasoning {run['settings']['reasoning']}, "
              f"{len(loaded[name])} items, {run['settings']['concurrency']} at once")
    if any(len(records) > len(shared) for records in loaded.values()):
        print(f"counts and cost cover the {len(shared)} items that every run has")
    for task in dict.fromkeys(task for task, _ in shared):
        if len({run["data_sha256"][task] for run in meta.values()}) > 1:
            print(f"{task}: the runs used different versions of the items")
    tasks = next(iter(summaries.values()))["tasks"]
    counts = {name: [f"{s['tasks'][name]['passed']}/{s['tasks'][name]['items']}" for s in summaries.values()]
              for name in tasks}
    counts["all"] = [f"{sum(task['passed'] for task in s['tasks'].values())}/{len(shared)}" for s in summaries.values()]
    print("\n" + speed.table({name: summary["speed"] for name, summary in summaries.items()}, counts))
    return 0


def _positive(text: str) -> int:
    if int(text) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return int(text)


def _json_object(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("run", help="send the tasks to a server and score the replies")
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True, help="served model name")
    run.add_argument("--output", type=Path, required=True, help="run directory, outside the repository")
    run.add_argument("--tasks", nargs="+", choices=TASKS,
                     help="default: all, without vision when the server takes no pictures")
    run.add_argument('--items', type=Path, help='use a frozen JSONL sample for a single task instead of its defaults')
    run.add_argument("--reasoning", choices=runner.REASONING_LEVELS, default="off")
    run.add_argument("--concurrency", type=_positive, default=runner.Settings.concurrency)
    run.add_argument("--max-tokens", type=_positive, help="replaces the cap of every item")
    run.add_argument("--limit", type=_positive, help="items per task: a smoke test, not a gate result")
    run.add_argument("--extra-body", type=_json_object, default={},
                     help='more request fields, for example \'{"speculative_mtp": false}\'')
    run.add_argument("--timeout", type=float, default=1800.0, help="seconds per request")
    run.set_defaults(action=_run)
    score = commands.add_parser("score", help="judge the stored replies of a run again")
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(action=_score)
    compare = commands.add_parser("compare", help="apply the task limits to a candidate and its reference")
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument('--retest-candidate', type=Path, help='candidate on additional disjoint items')
    compare.add_argument('--retest-reference', type=Path, help='reference on the same additional items')
    compare.add_argument('--final-candidate', type=Path, help='candidate on a third frozen set after an unclear retest')
    compare.add_argument('--final-reference', type=Path, help='reference on that same final set')
    compare.add_argument("--output", type=Path, help="write the full comparison as JSON")
    compare.set_defaults(action=_compare)
    show = commands.add_parser("show", help="put runs side by side: passed items and cost")
    show.add_argument("runs", type=Path, nargs="+")
    show.set_defaults(action=_show)
    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
