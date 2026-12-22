#!/usr/bin/env python3
"""Generate or check the freshness summary and detailed benchmark status tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts._bench_registry import load_registry  # noqa: E402

registry = load_registry()
check_generated_blocks = registry.check_generated_blocks
evaluate = registry.evaluate
freshness_summary_block = registry.freshness_summary_block
generated_target = registry.generated_target
latest_rows = registry.latest_rows
load_catalog = registry.load_catalog
load_measurements = registry.load_measurements
replace_generated_blocks = registry.replace_generated_blocks
status_document = registry.status_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="update generated benchmark tables")
    action.add_argument("--check", action="store_true", help="fail if generated benchmark tables are stale")
    parser.add_argument("--target", default="HEAD", help="target commit for --write")
    parser.add_argument(
        "--readme",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "README.md",
        help="benchmark report markdown",
    )
    parser.add_argument(
        "--status",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "STATUS.md",
        help="detailed generated status document",
    )
    args = parser.parse_args(argv)
    readme = args.readme.resolve()
    status_path = args.status.resolve()
    catalog = load_catalog(REPO_ROOT)
    records = load_measurements(REPO_ROOT)
    text = readme.read_text(encoding="utf-8")

    try:
        if args.check:
            target = generated_target(text, readme)
            _, rows = evaluate(records, root=REPO_ROOT, target_ref=target, catalog=catalog)
            latest = latest_rows(rows)
            check_generated_blocks(
                text,
                {"FRESHNESS": freshness_summary_block(latest, target=target)},
                path=readme,
            )
            expected_status = status_document(latest, target=target)
            if not status_path.is_file() or status_path.read_text(encoding="utf-8") != expected_status:
                raise ValueError(
                    f"{status_path}: status tables are stale; run python3 scripts/bench_tables.py --write"
                )
            print(f"benchmark tables are current for {target[:9]}")
            return 0
        target, rows = evaluate(records, root=REPO_ROOT, target_ref=args.target, catalog=catalog)
        latest = latest_rows(rows)
        blocks = {"FRESHNESS": freshness_summary_block(latest, target=target)}
        updated = replace_generated_blocks(text, blocks, path=readme)
        status_text = status_document(latest, target=target)
    except (OSError, ValueError) as error:
        print(f"benchmark table error: {error}", file=sys.stderr)
        return 2

    changed = False
    if updated != text:
        readme.write_text(updated, encoding="utf-8")
        changed = True
        print(f"updated {readme} for {target[:9]}")
    if not status_path.is_file() or status_path.read_text(encoding="utf-8") != status_text:
        status_path.write_text(status_text, encoding="utf-8")
        changed = True
        print(f"updated {status_path} for {target[:9]}")
    if not changed:
        print(f"benchmark tables already current for {target[:9]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
