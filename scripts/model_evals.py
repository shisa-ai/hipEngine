#!/usr/bin/env python3
"""Judge-free task evals: tool calls, code, math, instructions (docs/reference/MODEL-EVALS.md).

    python scripts/model_evals.py run --base-url http://127.0.0.1:8000 --model NAME --output runs/production
    python scripts/model_evals.py compare --candidate runs/production --reference runs/strict

``run`` continues an interrupted run in the same directory. ``score`` judges
stored replies again. Exit status: 0 passed or complete, 1 a task lost more than
its limit or items have no reply, 2 cannot run or cannot compare.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hipengine.benchmark.evals import report, runner  # noqa: E402
from hipengine.benchmark.evals.client import ChatClient  # noqa: E402
from hipengine.benchmark.evals.tasks import TASKS  # noqa: E402
from hipengine.benchmark.evals.types import EvalError  # noqa: E402
from hipengine.benchmark.provenance import collect_repo_state  # noqa: E402


def _run(args: argparse.Namespace) -> int:
    settings = runner.Settings(model=args.model, tasks=tuple(dict.fromkeys(args.tasks)), reasoning=args.reasoning,
                               max_tokens=args.max_tokens, limit=args.limit, concurrency=args.concurrency,
                               extra_body=args.extra_body)
    client = ChatClient(args.base_url, api_key=os.environ.get("OPENAI_API_KEY"), timeout_s=args.timeout)
    details = {"base_url": args.base_url, "started_at": datetime.now(timezone.utc).isoformat(),
               "runner": collect_repo_state(ROOT)}

    def progress(record: dict) -> None:
        outcome = record["error"] or (record["verdict"]["reason"] or "passed")
        print(f"{record['task']}/{record['id']}: {outcome}", file=sys.stderr, flush=True)

    records = runner.run(settings, [TASKS[name] for name in settings.tasks], client, args.output,
                         details=details, progress=progress)
    return _finish(args.output, records)


def _score(args: argparse.Namespace) -> int:
    records = runner.rescore(TASKS.values(), runner.load_records(args.output))
    runner.write_records(args.output, records)
    return _finish(args.output, records)


def _finish(output: Path, records: list[dict]) -> int:
    summary = report.summarize(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, task in summary["tasks"].items():
        failures = ", ".join(f"{count} {reason}" for reason, count in task["failures"].items())
        errors = f", {task['errors']} without a reply" if task["errors"] else ""
        print(f"{name:13} {task['passed']:3} of {task['items']}{errors}" + (f"  ({failures})" if failures else ""))
    return 0 if summary["complete"] else 1


def _describe(run: dict) -> str:
    """The served model, its quant and its execution profile, as far as the server names them."""

    model = run["server"].get("model")
    if not isinstance(model, dict):
        return run["settings"]["model"]
    profile = model.get("execution_profile")
    names = (model.get("id"), model.get("quant"), profile.get("resolved") if isinstance(profile, dict) else profile)
    return ", ".join(name for name in names if name)


def _compare(args: argparse.Namespace) -> int:
    result = report.compare(runner.load_records(args.candidate), runner.load_records(args.reference))
    result["runs"] = {name: json.loads((path / "run.json").read_text(encoding="utf-8"))
                      for name, path in (("candidate", args.candidate), ("reference", args.reference))}
    for name, run in result["runs"].items():
        print(f"{name}: {_describe(run)}")
    if result["runs"]["candidate"]["settings"]["limit"]:
        print("limited run: a smoke test, not a gate result")
    for name, task in result["tasks"].items():
        print(f"{name:13} {'ok  ' if task['passed'] else 'FAIL'} net loss {task['net_loss']} of {task['items']}, "
              f"limit {task['allowed_loss']}")
    stats = result["paired"]["paired"]
    print(f"all tasks: {len(result['lost'])} lost, {len(result['gained'])} gained, "
          f"exact p = {stats['mcnemar_exact_p']:.3f}")
    for name in ("lost", "gained"):
        if result[name]:
            print(f"{name}: {' '.join(result[name])}")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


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
    run.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    run.add_argument("--reasoning", choices=runner.REASONING_LEVELS, default="off")
    run.add_argument("--concurrency", type=_positive, default=4)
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
    compare.add_argument("--output", type=Path, help="write the full comparison as JSON")
    compare.set_defaults(action=_compare)
    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
