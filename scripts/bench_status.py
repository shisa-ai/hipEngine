#!/usr/bin/env python3
"""Show benchmark measurement provenance and freshness against a target commit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts._bench_registry import load_registry  # noqa: E402

registry = load_registry()
evaluate = registry.evaluate
latest_rows = registry.latest_rows
load_catalog = registry.load_catalog
load_measurements = registry.load_measurements


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="HEAD", help="commit or ref to evaluate against")
    parser.add_argument("--model", help="case-insensitive model substring")
    parser.add_argument("--benchmark", help="benchmark kind filter")
    parser.add_argument("--host", help="host filter")
    parser.add_argument("--status", choices=("MEASURED", "UNCHANGED", "REVIEW", "REFRESH", "MISSING", "UNKNOWN", "HISTORICAL"))
    parser.add_argument("--refresh", action="store_true", help="show only REFRESH/REVIEW/UNKNOWN rows")
    parser.add_argument("--explain", action="store_true", help="show changed paths behind each status")
    parser.add_argument("--all", action="store_true", help="include superseded records")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    catalog = load_catalog(REPO_ROOT)
    records = load_measurements(REPO_ROOT)
    target, rows = evaluate(records, root=REPO_ROOT, target_ref=args.target, catalog=catalog)
    if not args.all:
        rows = latest_rows(rows)
    if args.model:
        needle = args.model.lower()
        rows = [row for row in rows if needle in row.measurement.model.lower() or needle in row.measurement.family.lower()]
    if args.benchmark:
        rows = [row for row in rows if row.measurement.benchmark == args.benchmark]
    if args.host:
        rows = [row for row in rows if row.measurement.host == args.host]
    if args.status:
        rows = [row for row in rows if row.result.status == args.status]
    if args.refresh:
        rows = [row for row in rows if row.result.status in {"REFRESH", "REVIEW", "UNKNOWN"}]

    if args.json:
        print(json.dumps({"target": target, "rows": [row.as_dict() for row in rows]}, indent=2, sort_keys=True))
        return 0

    print(f"Benchmark freshness — target {target[:9]}")
    if not rows:
        print("No matching measurements.")
        return 0
    width = max(len(row.measurement.model) for row in rows)
    print(
        f"{'Model'.ljust(width)}  {'Host':8}  {'Benchmark':14}  {'Tested':10}  "
        f"{'Release':10}  {'Commit':9}  Status"
    )
    for row in sorted(rows, key=lambda item: (item.measurement.model.lower(), item.measurement.host, item.measurement.benchmark)):
        record = row.measurement
        print(
            f"{record.model.ljust(width)}  {record.host:8}  {record.benchmark:14}  "
            f"{record.measured_at:10}  {record.release:10}  {record.commit[:9]:9}  {row.result.status}"
        )
        if args.explain:
            print(f"  reason: {row.result.reason}")
            for label, paths in (
                ("refresh", row.result.refresh_paths),
                ("review", row.result.review_paths),
                ("dirty refresh", row.result.dirty_refresh_paths),
                ("dirty review", row.result.dirty_review_paths),
            ):
                for path in paths:
                    print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
