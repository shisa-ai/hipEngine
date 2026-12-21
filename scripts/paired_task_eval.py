#!/usr/bin/env python3
"""Paired task-eval report and reference-noise checker.

``compare`` reads JSONL rows with candidate/reference pass flags and optional
token/time fields, then prints pass rates, paired difference with exact
McNemar p-value and 95% interval, category breakdown, token/time ratios and
timeout counts.  ``noise`` compares two runs of the same reference arm to find
rows the reference itself flips.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import json

from hipengine.benchmark.paired_task_eval import (
    compare_task_eval,
    reference_noise_report,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: row must be an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def _write(path: Path | None, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if path is None:
        print(text)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _print_compare(report: Mapping[str, Any]) -> None:
    paired = report["paired"]
    candidate = report["candidate"]
    reference = report["reference"]
    arms = report["arms"]
    diff = paired["candidate_minus_reference"]
    ci = paired["ci95"]
    diff_text = "n/a" if diff is None else f"{diff * 100:+.1f} pts"
    ci_text = "n/a" if ci is None else f"[{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}] pts"
    print(
        f"{candidate} {arms[candidate]['answered_passes']}/{arms[candidate]['answered_rows']} "
        f"vs {reference} {arms[reference]['answered_passes']}/{arms[reference]['answered_rows']}; "
        f"paired {diff_text} (95% {ci_text}), exact McNemar p={paired['mcnemar_exact_p']:.4g}; "
        f"timeouts {candidate}={arms[candidate]['timeouts']} {reference}={arms[reference]['timeouts']}"
    )
    token_ratio = report["token_ratio"]
    if token_ratio["rows"]:
        print(
            f"token ratio {candidate}/{reference}: median {token_ratio['median']:.3f}, "
            f"total {token_ratio['total_ratio']:.3f} over {token_ratio['rows']} rows"
        )


def compare(args: argparse.Namespace) -> int:
    rows = _load_jsonl(args.input)
    report = compare_task_eval(
        rows,
        candidate_label=args.candidate_label,
        reference_label=args.reference_label,
        group_by=args.group_by,
    )
    _write(args.output, report)
    _print_compare(report)
    return 0


def noise(args: argparse.Namespace) -> int:
    report = reference_noise_report(_load_jsonl(args.input_a), _load_jsonl(args.input_b))
    _write(args.output, report)
    print(
        f"reference noise: {report['flip_count']}/{report['rows']} rows flipped "
        f"({report['flip_rate'] * 100:.1f}%)"
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    compare_parser = sub.add_parser("compare", help="paired candidate/reference task eval")
    compare_parser.add_argument("--input", type=Path, required=True)
    compare_parser.add_argument("--candidate-label", default="candidate")
    compare_parser.add_argument("--reference-label", default="reference")
    compare_parser.add_argument("--group-by", default="category")
    compare_parser.add_argument("--output", type=Path, default=None)
    compare_parser.set_defaults(func=compare)
    noise_parser = sub.add_parser("noise", help="reference-run flip report")
    noise_parser.add_argument("--input-a", type=Path, required=True)
    noise_parser.add_argument("--input-b", type=Path, required=True)
    noise_parser.add_argument("--output", type=Path, default=None)
    noise_parser.set_defaults(func=noise)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
