#!/usr/bin/env python3
"""Import release_bench rates artifacts into structured measurement records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts._bench_registry import load_registry  # noqa: E402

registry = load_registry()
MEASUREMENTS_DIR = registry.MEASUREMENTS_DIR
import_rates_records = registry.import_rates_records
load_catalog = registry.load_catalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, help="repo-relative rates.json path")
    parser.add_argument("--date", required=True, help="measurement date YYYY-MM-DD")
    parser.add_argument("--host", required=True, help="host id, e.g. gfx1151")
    parser.add_argument("--write", action="store_true", help="write records under benchmarks/registry/measurements")
    args = parser.parse_args(argv)
    catalog = load_catalog(REPO_ROOT)
    records = import_rates_records(
        REPO_ROOT,
        artifact=args.artifact,
        measured_at=args.date,
        host=args.host,
        catalog=catalog,
    )
    if not args.write:
        print(json.dumps(records, indent=2, sort_keys=True))
        return 0
    destination = REPO_ROOT / MEASUREMENTS_DIR
    destination.mkdir(parents=True, exist_ok=True)
    for record in records:
        path = destination / f"{record['id']}.json"
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
