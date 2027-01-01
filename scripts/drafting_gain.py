#!/usr/bin/env python3
"""How much drafts bring, by engine: a Markdown table from the cells of ``scripts/load_bench.py``.

    python3 scripts/drafting_gain.py CELLS.json [MORE.json ...] \\
        --engine hipEngine=default/plain --engine Gufo=gufo-dflash2/gufo-off

An engine is named with its arm that drafts and its arm that does not. A file is what ``load_bench.py --output`` writes,
or a list of such cells as filed under ``benchmarks/results``. Every number is a median over the rounds in the files, and
the gain is the quotient of the unrounded medians. Of filed cells, ``--state`` picks a commit of hipEngine; the cells of
the other engines have to be from the same rounds.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(paths: list[Path], state: str | None) -> dict[tuple[str, str, int], list[float]]:
    speeds: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for path in paths:
        data = json.loads(path.read_text())
        for cell in data["cells"] if isinstance(data, dict) else data:
            if state is not None and cell.get("state") not in (None, state):
                continue
            requests = cell["requests_at_once"] if "requests_at_once" in cell else cell["in_flight"]
            speeds[cell["arm"], cell["kind"], int(requests)].append(float(cell["tokens_per_second"]))
    return speeds


def table(speeds: dict[tuple[str, str, int], list[float]], engines: list[tuple[str, str, str]]) -> str:
    """One row per kind of text and number of requests that every engine has with and without drafts."""

    needed = [arm for _, drafts, plain in engines for arm in (drafts, plain)]
    missing = [arm for arm in needed if not any(key[0] == arm for key in speeds)]
    if missing:
        raise SystemExit(f"no cells of {', '.join(missing)}; there are {', '.join(sorted({key[0] for key in speeds}))}")
    kinds = list(dict.fromkeys(kind for _, kind, _ in speeds))
    rows = sorted({(kinds.index(kind), requests) for _, kind, requests in speeds})
    heads = ["Text, requests at once"]
    heads += [f"{name}: {what}" for name, _, _ in engines for what in ("no drafts", "drafts", "gain")]
    first = engines[0][0]
    heads += [f"{first} / {name}: {what}" for name, _, _ in engines[1:] for what in ("no drafts", "drafts")]
    lines = ["| " + " | ".join(heads) + " |", "| --- |" + " ---: |" * (len(heads) - 1)]
    for place, requests in rows:
        kind = kinds[place]
        if any((arm, kind, requests) not in speeds for arm in needed):
            continue
        pairs = [(median(speeds[plain, kind, requests]), median(speeds[drafts, kind, requests]))
                 for _, drafts, plain in engines]
        cells = [f"{kind}, {requests}"]
        for plain, drafted in pairs:
            cells += [f"{plain:.0f}", f"{drafted:.0f}", f"{100 * (drafted / plain - 1):+.0f}%"]
        for plain, drafted in pairs[1:]:
            cells += [f"{100 * pairs[0][0] / plain:.0f}%", f"{100 * pairs[0][1] / drafted:.0f}%"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _engine(text: str) -> tuple[str, str, str]:
    name, _, arms = text.partition("=")
    drafts, _, plain = arms.partition("/")
    if not (name and drafts and plain):
        raise argparse.ArgumentTypeError("an engine is NAME=ARM_WITH_DRAFTS/ARM_WITHOUT")
    return name, drafts, plain


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cells", nargs="+", type=Path)
    parser.add_argument("--engine", action="append", type=_engine, required=True, metavar="NAME=DRAFTS/PLAIN")
    parser.add_argument("--state", help="Commit of hipEngine whose cells are used, where they say one.")
    args = parser.parse_args(argv)
    print(table(read(args.cells, args.state), args.engine))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
