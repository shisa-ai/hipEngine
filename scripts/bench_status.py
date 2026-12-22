#!/usr/bin/env python3
"""Show benchmark measurement provenance and freshness against a target commit."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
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
    parser.add_argument('--since', help='show only configurations affected by changes since this ref')
    parser.add_argument('--details', action='store_true', help='show individual measurements')
    parser.add_argument('--paths', action='store_true', help='include every matching path')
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
    if args.model:
        needle = args.model.lower()
        records = [r for r in records if needle in r.model.lower() or needle in r.family.lower()]
    if args.host:
        records = [r for r in records if r.host == args.host]
    if args.benchmark:
        records = [r for r in records if r.benchmark == args.benchmark]
    if args.since:
        base = registry.resolve_commit(REPO_ROOT, args.since)
        before = [replace(r, commit=base) for r in records]
        target, impacts = evaluate(before, root=REPO_ROOT, target_ref=args.target, catalog=catalog)
        rows = [registry.StatusRow(record, impact.result) for record, impact in zip(records, impacts)
                if impact.result.status in {'REFRESH', 'REVIEW'}]
    else:
        target, rows = evaluate(records, root=REPO_ROOT, target_ref=args.target, catalog=catalog)
    if not args.all:
        rows = latest_rows(rows)
    if args.status:
        rows = [row for row in rows if row.result.status == args.status]
    if args.refresh:
        rows = [row for row in rows if row.result.status in {"REFRESH", "REVIEW", "UNKNOWN"}]

    if args.json:
        print(json.dumps({'target': target, 'since': base if args.since else None,
                          'rows': [row.as_dict() for row in rows]}, indent=2, sort_keys=True))
        return 0

    title = f'Benchmark impact {base[:9]}..{target[:9]}' if args.since else f'Benchmark freshness — {target[:9]}'
    print(title + (' + local changes' if any(r.result.dirty_review_paths or r.result.dirty_refresh_paths for r in rows) else ''))
    if not rows:
        print("No matching measurements.")
        return 0
    if not any((args.details, args.model, args.all, args.explain, args.paths, args.status)):
        for host in sorted({r.measurement.host for r in rows}):
            group = [r for r in rows if r.measurement.host == host]
            counts = Counter(r.result.status for r in group)
            labels = ', '.join(f'{counts[s]} {s.lower()}' for s in registry.STATUSES if counts[s])
            print(f'{host}: {len({r.measurement.model for r in group})} models · {labels}')
        print('Use --details for rows or --model NAME --explain for reasons. Refresh flags are not regressions.')
        return 0
    width = max(len(row.measurement.model) for row in rows)
    print(
        f"{'Model'.ljust(width)}  {'Host':8}  {'ROCm':16}  {'Quant':19}  {'Mode':10}  {'Tested':10}  "
        f"{'Release':10}  {'Commit':9}  Status"
    )
    for row in sorted(rows, key=lambda item: (item.measurement.model.lower(), item.measurement.host, item.measurement.benchmark)):
        record = row.measurement
        print(
            f'{record.model.ljust(width)}  {record.host:8}  {record.runtime:16}  {record.quant:19}  {record.mode:10}  '
            f"{record.measured_at:10}  {record.release:10}  {record.commit[:9]:9}  {row.result.status}"
        )
        if args.explain or args.paths:
            print(f"  reason: {row.result.reason}")
            for label, paths in (
                ("refresh", row.result.refresh_paths),
                ("review", row.result.review_paths),
                ("dirty refresh", row.result.dirty_refresh_paths),
                ("dirty review", row.result.dirty_review_paths),
            ):
                for path in paths if args.paths else paths[:2]:
                    print(f'  {label}: {path}')
                if not args.paths and len(paths) > 2:
                    print(f'  +{len(paths) - 2} more {label} paths (--paths)')
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        sys.stdout = None
    except (OSError, ValueError) as error:
        sys.exit(f'benchmark status: {error}')
