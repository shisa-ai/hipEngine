#!/usr/bin/env python3
"""Score ``code_graph.py impact`` on edits that a later commit had to correct.

Each case in ``code_graph_cases.tsv`` names an earlier commit and the later one.
A hit is a function the earlier commit left alone, the later one changed, and
``impact`` on the earlier commit lists. The baseline lists the unchanged
functions of the edited files, nearest to an edit first.

``tuned`` cases were looked at while the ranking was written, so only
``untuned`` ones say how it does on new edits. This is a developer benchmark,
not a check: nothing passes or fails. It takes about a minute on 32 cores.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import code_graph as g  # noqa: E402

CUTS = (1, 5, 10)


def edited_functions(before: str, after: str) -> set[tuple[str, str]]:
    """Functions that exist on both sides and differ."""

    paths = g._git("diff", "--name-only", "--no-renames", before, after, "--", g.PACKAGE).split()
    paths = [p for p in paths if p.endswith(".py")]
    sides = [{name: g.functions(g.Module(name, path, source, ast.parse(source)))
              for path, source in (g.read_revision(rev, paths) if paths else {}).items()
              for name in [g._module_name(path, g.ROOT)]} for rev in (before, after)]
    return {(c.function.module.name, c.function.name) for c in g.changed_functions(*sides) if c.kind == "changed"}


def score(case: tuple[str, str, str, str]) -> dict | None:
    earlier, later, group, note = case
    gc.disable()
    graph = g.Graph(sources=g.read_revision(earlier, [g.PACKAGE]))
    paths = set(g._git("diff", "--name-only", "--no-renames", f"{earlier}^", earlier, "--", g.PACKAGE).split())
    changes, _, leads = g.compare(graph, f"{earlier}^", paths)
    edited = {(c.function.module.name, c.function.name) for c in changes}
    index = {name: g.functions(graph.modules[name]) for name in
             {m for m, _ in edited_functions(f"{later}^", later)} | {m for m, _ in edited} if name in graph.modules}
    wanted = {(m, f) for m, f in edited_functions(f"{later}^", later) if f in index.get(m, {})} - edited
    if not wanted:
        return None  # The later commit changed only what the earlier one had.
    listed = [(lead.function.module.name, lead.function.name) for lead in leads]
    near: dict[tuple[str, str], int] = {}
    for change in changes:
        for name, f in index.get(change.function.module.name, {}).items():
            key, gap = (change.function.module.name, name), abs(f.node.lineno - change.function.node.lineno)
            if key not in edited:
                near[key] = min(gap, near.get(key, gap))
    nearest = sorted(near, key=lambda k: (near[k], k))
    first = next((i for i, key in enumerate(listed) if key in wanted), None)
    return {
        "earlier": earlier, "later": later, "set": group, "note": note,
        "corrected": sorted(".".join(key) for key in wanted),
        "rank": None if first is None else first + 1,
        "found": None if first is None else listed[first][1],
        "reasons": [] if first is None else list(leads[first].reasons),
        "nearest_rank": next((i + 1 for i, key in enumerate(nearest) if key in wanted), None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("code_graph_cases.tsv"))
    parser.add_argument("--jobs", type=int, default=max(1, min(14, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--json", action="store_true", help="every case, with its rank and the reasons given")
    args = parser.parse_args()
    cases = [tuple(line.split("\t", 3)) for line in args.cases.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    with ProcessPoolExecutor(args.jobs) as pool:
        scored = [row for row in pool.map(score, cases) if row]
    if args.json:
        print(json.dumps(scored, indent=1))
        return 0
    for row in scored:
        print(f"{row['earlier']} -> {row['later']} {row['set']:7} rank {row['rank'] or '-':>3} "
              f"nearest {row['nearest_rank'] or '-':>3}  {row['found'] or ''}: {'; '.join(row['reasons'][:2])}"[:200])
    for group in sorted({row["set"] for row in scored}):
        rows = [row for row in scored if row["set"] == group]
        for label, key in (("impact", "rank"), ("nearest code", "nearest_rank")):
            hits = ", ".join(f"top {cut}: {sum((row[key] or cut + 1) <= cut for row in rows)}" for cut in CUTS)
            print(f"{group:7} {len(rows):3} cases  {label:12}  {hits}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
