#!/usr/bin/env python3
"""hipEngine cleanup audit.

Inventory the debt mechanically, triage it durably, and gate against it growing.

    python3 audit/audit.py inventory          # re-extract every inventory
    python3 audit/audit.py status             # where the cleanup stands
    python3 audit/audit.py open kernels -n 20 # untriaged rows, most signals first
    python3 audit/audit.py show flag/HIPENGINE_X
    python3 audit/audit.py triage flag/HIPENGINE_X --tag LOST-OPT \
        --do promote --severity high --note "why"
    python3 audit/audit.py open --stale       # decisions whose evidence moved, with the change
    python3 audit/audit.py confirm flag/HIPENGINE_X --note "still holds: why"
    python3 audit/audit.py check              # the gate
    python3 audit/audit.py report             # write a dated run

Stdlib only. See audit/README.md for the model.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from hipaudit import core, report                     # noqa: E402
from hipaudit.core import Row, Triage                 # noqa: E402
from hipaudit.inventory import EXTRACTORS             # noqa: E402
from hipaudit.checks import CHECKS                    # noqa: E402


def run_inventory(kinds: list[str] | None) -> dict:
    meta: dict = {}
    for name, extract in sorted(EXTRACTORS.items()):
        if kinds and name not in kinds:
            continue
        rows, info = extract()
        path = core.save_inventory(name, rows, info)
        meta[name] = info
        print(f"{name:12} {len(rows):5} rows -> {path.relative_to(core.REPO_ROOT)}")
    meta_path = core.INVENTORY_DIR / "meta.json"
    existing = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    existing.update(meta)
    existing["generated"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    existing["commit"] = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=core.REPO_ROOT,
        capture_output=True, text=True).stdout.strip()
    meta_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    #  A rescan must land on the same audit items, even when their text was
    #  edited. Re-attach any decision whose row id moved, and say so out loud.
    #  Rows come from both stores: a decision recorded against a finding is not
    #  an orphan just because this command only regenerated the inventory.
    rows, decisions = core.load_all(), core.load_triage()
    moved = core.rebind(rows, decisions)
    if moved:
        core.save_triage(decisions)
        print(f"\nre-matched {len(moved)} decision(s) to their renamed row:")
        for old, new, score in moved:
            print(f"  {old}\n    -> {new}  (similarity {score})")
    lost = core.orphaned(rows, decisions)
    if lost:
        print(f"\n{len(lost)} decision(s) no longer match any row — "
              f"`audit.py orphans` to review")
    return existing


def ensure_current(force: bool = False, quiet: bool = True) -> bool:
    """Bring the generated rows in step with the tree; True if it rescanned.

    Rows are a pure function of the tracked tree, so they are a local cache
    (git-ignored), not committed state: another agent's commit never makes your
    copy stale, and two agents never conflict over them. The cache is reused
    while the tree fingerprint and the extractor code are unchanged.
    """
    stamp = core.INVENTORY_DIR / ".fingerprint"
    current = core.tree_fingerprint()
    have = stamp.read_text().strip() if stamp.exists() else ""
    if not force and have == current and (core.INVENTORY_DIR / "flags.json").exists():
        return False
    if quiet:
        print("audit: the tree changed since the last scan; rescanning (~40 s)", file=sys.stderr)
    import contextlib
    import io
    sink = io.StringIO() if quiet else sys.stdout
    with contextlib.redirect_stdout(sink):
        run_inventory(None)
        run_scan(None)
    if quiet:
        tail = [line for line in sink.getvalue().splitlines()
                if line.startswith(("re-matched", "  ")) or "no longer match" in line]
        for line in tail:
            print(line, file=sys.stderr)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(current + "\n", encoding="utf-8")
    return True


def run_scan(names: list[str] | None) -> dict:
    """Run the code checks and queue what they found."""
    meta: dict = {}
    for name, check in sorted(CHECKS.items()):
        if names and name not in names:
            continue
        rows, info = check()
        path = core.save_findings(name, rows, info)
        meta[name] = info
        print(f"{name:24} {len(rows):5} findings -> {path.relative_to(core.REPO_ROOT)}")
    rows, decisions = core.load_all(), core.load_triage()
    moved = core.rebind(rows, decisions)
    if moved:
        core.save_triage(decisions)
        print(f"\nre-matched {len(moved)} decision(s) after the rescan")
    return meta


def cmd_scan(args) -> int:
    run_scan(args.check or None)
    return 0


def cmd_queue(args) -> int:
    """What can actually be fixed, ranked by how many findings share one cause."""
    findings, decisions = core.load_findings(), core.load_triage()
    state = core.reconcile(findings, decisions)
    todo = state["open"] + state["expired"] + state["stale"]
    if args.check:
        todo = [r for r in todo if r.kind == args.check]
    import collections
    groups = collections.defaultdict(list)
    for row in todo:
        groups[(row.kind, row.evidence.get("fix", ""))].append(row)
    print(f"{len(todo)} open finding(s) in {len(groups)} group(s); "
          f"{len(state['triaged'])} already decided\n")
    for (kind, fix), rows in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:args.number]:
        print(f"[{kind}] {len(rows)} finding(s)")
        print(f"  why: {rows[0].signals[0] if rows[0].signals else '-'}")
        print(f"  fix: {fix[:200]}")
        for row in rows[:args.examples]:
            print(f"    {row.location}  {row.title[:88]}")
        if len(rows) > args.examples:
            print(f"    ... {len(rows) - args.examples} more")
        print()
    return 0


def load_meta() -> dict:
    path = core.INVENTORY_DIR / "meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def cmd_inventory(args) -> int:
    run_inventory(args.kind or None)
    return 0


def cmd_status(args) -> int:
    rows, decisions = core.load_all(), core.load_triage()
    if not rows:
        print("no inventory yet — run `python3 audit/audit.py inventory`", file=sys.stderr)
        return 1
    meta = load_meta()
    print(f"rows scanned {meta.get('generated', '?')} at {meta.get('commit', '?')}\n")
    print(report.state_table(rows, decisions))
    budget = report.load_budget().get("open", {})
    gated, ungated = report.open_counts(rows, decisions)
    if budget or gated or ungated:
        over = {k: (n, budget.get(k, 0)) for k, n in sorted(gated.items())
                if n > budget.get(k, 0)}
        line = "budget: " + ("over in " + ", ".join(f"{k} {a}>{b}" for k, (a, b) in over.items())
                              if over else "within budget")
        if ungated:
            line += ("; outside the gate: "
                     + ", ".join(f"{k} {n} open" for k, n in sorted(ungated.items())))
        print("\n" + line)
    state = core.reconcile(rows, decisions)
    if state["stale"]:
        print(f"\n{len(state['stale'])} triaged row(s) changed since the decision — "
              f"`audit.py open --stale`")
    due = core.expired(decisions)
    if due:
        print(f"{len(due)} decision(s) past their review date — `audit.py expiring`")
    lost = core.orphaned(rows, decisions)
    if lost:
        print(f"{len(lost)} decision(s) match no row — `audit.py orphans`")
    return 0


def _rank(row: Row) -> tuple:
    return (-len(row.signals), row.id)


def cmd_open(args) -> int:
    rows, decisions = core.load_all(), core.load_triage()
    if args.kind:                     # accept either the row kind or the extractor name
        want = args.kind.rstrip("s")
        rows = [r for r in rows if r.kind == want]
    state = core.reconcile(rows, decisions)
    picked = state["stale"] if args.stale else state["open"]
    if args.signal:
        picked = [r for r in picked if any(args.signal.lower() in s.lower() for s in r.signals)]
    picked.sort(key=_rank)
    label = "stale" if args.stale else "untriaged"
    print(f"{len(picked)} {label} row(s)" + (f" matching {args.signal!r}" if args.signal else ""))
    for row in picked[:args.number]:
        print(f"\n{row.id}\n  {row.title[:100]}\n  {row.location}")
        if args.stale:
            decision = decisions[row.id]
            print(f"  decided {decision.tag}/{decision.disposition}: {decision.note[:110]}")
            if decision.basis:
                print("  changed since the decision:")
                for change in core.basis_changes(decision.basis, core.compact_basis(row.basis())):
                    print(f"    {change[:140]}")
            else:
                print("  (decision predates recorded bases; compare `show` with the note)")
            continue
        for signal in row.signals:
            print(f"    - {signal}")
    if len(picked) > args.number:
        print(f"\n... {len(picked) - args.number} more; raise -n or narrow with --signal")
    return 0


def cmd_orphans(args) -> int:
    """Decisions with no row: the debt went away, or an item changed past recognition."""
    rows, decisions = core.load_all(), core.load_triage()
    lost = core.orphaned(rows, decisions)
    if not lost:
        print("every decision still matches a row")
        return 0
    print(f"{len(lost)} decision(s) match no current row:\n")
    for decision in lost:
        print(f"{decision.id}\n  {decision.tag}/{decision.disposition} — {decision.note[:110]}")
        print(f"  decided {decision.decided} by {decision.by or 'unknown'}")
        print("  compare open rows before deciding; refresh archives absent decisions without resolving them")
    return 0


def cmd_archive(args) -> int:
    """List history, or archive absent decisions after a complete rescan."""
    if args.apply:
        ensure_current(force=True)
        rows, decisions = core.load_all(), core.load_triage()
        archived = core.archive_orphans(rows, decisions)
        core.save_triage(decisions)
        print(f"archived {len(archived)} absent decision(s); no work marked resolved")
    history = core.load_archive()
    print(f"{len(history)} archived decision(s)")
    for decision in history[:args.number]:
        print(f"{decision.id}  archived {decision.archived}  "
              f"{decision.tag}/{decision.disposition}  resolved={decision.resolved}")
    return 0


def cmd_expiring(args) -> int:
    rows, decisions = core.load_all(), core.load_triage()
    due = core.expired(decisions)
    if not due:
        print("no decision has expired")
        return 0
    print(f"{len(due)} decision(s) past their review date:\n")
    for decision in due:
        print(f"{decision.id}\n  expired {decision.expires}  ({decision.tag}/{decision.disposition})")
        print(f"  {decision.note[:110]}")
    return 0


def cmd_show(args) -> int:
    rows = {r.id: r for r in core.load_all()}
    row = rows.get(args.id)
    if row is None:
        print(f"no such row: {args.id}", file=sys.stderr)
        return 1
    print(json.dumps(row.to_dict(), indent=2))
    decision = core.load_triage().get(args.id)
    if decision:
        print("\ntriage:")
        print(json.dumps(dataclasses.asdict(decision), indent=2))
    return 0


def cmd_triage(args) -> int:
    rows = {r.id: r for r in core.load_all()}
    row = rows.get(args.id)
    if row is None:
        print(f"no such row: {args.id} — run `inventory`/`scan` first, or check `open`", file=sys.stderr)
        return 1
    decisions = core.load_triage()
    decision = Triage(
        id=args.id, tag=args.tag, disposition=args.do, severity=args.severity,
        note=args.note, decided=dt.date.today().isoformat(),
        by=args.by or subprocess.run(["git", "config", "user.name"], capture_output=True,
                                     text=True).stdout.strip() or "unknown",
        evidence_hash=row.evidence_hash, resolved=args.resolved,
        expires=args.expires, last_reviewed=dt.date.today().isoformat(), hints=row.hints,
        basis=core.compact_basis(row.basis()),
    )
    problems = decision.problems()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    decisions[args.id] = decision
    core.save_triage(decisions)
    print(f"recorded {args.tag}/{args.do} for {args.id}")
    return 0


def cmd_confirm(args) -> int:
    """Re-affirm decisions against the row as it is now, keeping what they decided."""
    rows = {r.id: r for r in core.load_all()}
    decisions = core.load_triage()
    today = dt.date.today().isoformat()
    failed = 0
    for row_id in args.ids:
        row, decision = rows.get(row_id), decisions.get(row_id)
        if row is None or decision is None:
            print(f"error: {row_id}: " + ("no such row" if row is None else "no decision to confirm"),
                  file=sys.stderr)
            failed += 1
            continue
        decision.evidence_hash = row.evidence_hash
        decision.basis = core.compact_basis(row.basis())
        decision.hints = row.hints
        decision.last_reviewed = today
        if args.expires is not None:
            decision.expires = args.expires
        if args.note:
            decision.note = f"{decision.note} [{today}: {args.note}]" if decision.note else args.note
        problems = decision.problems()
        if decision.is_expired(today):
            problems.append(f"review date {decision.expires} has passed — pass --expires")
        if problems:
            for problem in problems:
                print(f"error: {row_id}: {problem}", file=sys.stderr)
            failed += 1
            continue
        print(f"confirmed {decision.tag}/{decision.disposition} for {row_id}")
    if failed:
        return 1
    core.save_triage(decisions)
    return 0


def cmd_check(args) -> int:
    errors: list[str] = []
    #  Always judged against the tree as it is now. No "inventory was stale"
    #  failure: rows are recomputed, so another agent's commit cannot leave this
    #  gate behind, and nothing generated needs committing.
    ensure_current(force=args.rescan, quiet=False)
    for decision in core.load_triage().values():
        for problem in decision.problems():
            errors.append(f"{decision.id}: {problem}")

    rows, decisions = core.load_all(), core.load_triage()
    state = core.reconcile(rows, decisions)
    budget = report.load_budget().get("open", {})
    gated, ungated = report.open_counts(rows, decisions)
    for kind, count in sorted(gated.items()):
        allowed = budget.get(kind, 0)
        if count > allowed:
            errors.append(
                f"{kind}: {count} gated untriaged rows exceeds the budget of {allowed}. "
                f"Triage the new rows; do not raise the budget.")

    print(report.state_table(rows, decisions))
    if ungated:
        print("\noutside the gate (untriaged, not counted): "
              + ", ".join(f"{k} {n}" for k, n in sorted(ungated.items()))
              + " — `audit.py open <kind>` lists them")
    if state["stale"]:
        print(f"\nwarning: {len(state['stale'])} triaged row(s) changed since the decision — "
              f"`audit.py open --stale`")
    if state["expired"]:
        print(f"\nwarning: {len(state['expired'])} decision(s) past their review date — "
              "`audit.py expiring`")
    if args.review and (state["stale"] or state["expired"]):
        errors.append("review required: stale or expired decisions remain")
    for message in errors:
        print(f"error: {message}", file=sys.stderr)
    if errors:
        return 1
    print("\naudit: ok")
    return 0


def cmd_report(args) -> int:
    rows, decisions = core.load_all(), core.load_triage()
    if not rows:
        print("no inventory — run `inventory` first", file=sys.stderr)
        return 1
    run = report.write_run(rows, decisions, load_meta())
    print(f"wrote {run.relative_to(core.REPO_ROOT)}/REPORT.md")
    return 0


def cmd_budget(args) -> int:
    rows, decisions = core.load_all(), core.load_triage()
    payload = report.save_budget(rows, decisions, lower_only=args.lower_only)
    print(json.dumps(payload, indent=2))
    return 0


def cmd_refresh(args) -> int:
    """Bring everything derived back in step with the tree, in one command.

    Safe to run at any time: it regenerates what is computed, ratchets the
    budget down but never up, and finishes by naming what needs a human.
    """
    print("== inventory and code checks ==")
    ensure_current(force=True, quiet=False)

    print("\n== archive absent decisions ==")
    rows, decisions = core.load_all(), core.load_triage()
    archived = core.archive_orphans(rows, decisions)
    core.save_triage(decisions)
    print(f"archived {len(archived)} decision(s); unresolved work is not marked resolved")

    print("\n== generated docs indexes ==")
    docs_gate = core.REPO_ROOT / "scripts" / "docs" / "check_docs.py"
    if docs_gate.exists():
        result = subprocess.run([sys.executable, str(docs_gate), "--write"], cwd=core.REPO_ROOT)
        if result.returncode:
            return result.returncode
    else:
        print("scripts/docs/check_docs.py not found; skipped")

    rows, decisions = core.load_all(), core.load_triage()
    report.save_budget(rows, decisions, lower_only=True)
    run = report.write_run(rows, decisions, load_meta())

    print("\n== state ==")
    print(report.state_table(rows, decisions))
    print(f"\nreport: {run.relative_to(core.REPO_ROOT)}/REPORT.md")

    state = core.reconcile(rows, decisions)
    todo = []
    budget = report.load_budget().get("open", {})
    gated, _ = report.open_counts(rows, decisions)
    over = {k: (gated.get(k, 0), v) for k, v in budget.items() if gated.get(k, 0) > v}
    if over:
        todo.append("untriaged rows grew past the budget in "
                    + ", ".join(f"{k} ({a} > {b})" for k, (a, b) in over.items())
                    + " — triage them; do not raise the budget")
    if state["stale"]:
        todo.append(f"{len(state['stale'])} decision(s) rest on evidence that moved "
                    f"— `audit.py open --stale`")
    if state["expired"]:
        todo.append(f"{len(state['expired'])} decision(s) are past their review date "
                    f"— `audit.py expiring`")
    lost = core.orphaned(rows, decisions)
    if lost:
        todo.append(f"{len(lost)} decision(s) match no row — `audit.py orphans`")

    print("\n== needs a human ==")
    if todo:
        for item in todo:
            print(f"  - {item}")
    else:
        print("  nothing; everything derived is current and within budget")
    print("\nCommit decision (audit/triage/), budget and docs/ changes with your change; "
          "rows and reports are a local cache.")
    return 0


NEEDS_CURRENT_ROWS = {cmd_status, cmd_open, cmd_show, cmd_triage, cmd_confirm, cmd_orphans,
                      cmd_queue, cmd_report, cmd_budget}


def main() -> int:
    # Performance advisories do not refresh debt stores or participate in their budget.
    if len(sys.argv) > 1 and sys.argv[1] == "perflint":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from hipaudit.perflint.cli import main as perflint_main

        return perflint_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("perflint", help="advisory source, trace and evidence analysis (perflint --help)")

    p = sub.add_parser("inventory", help="re-extract the inventories")
    p.add_argument("kind", nargs="*", choices=sorted(EXTRACTORS) or None)
    p.set_defaults(fn=cmd_inventory)

    p = sub.add_parser("scan", help="run the code checks and queue what they find")
    p.add_argument("check", nargs="*", choices=sorted(CHECKS) or None)
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("queue", help="findings that can be fixed, grouped by cause")
    p.add_argument("--check", help="only this check")
    p.add_argument("-n", "--number", type=int, default=8, help="groups to show")
    p.add_argument("-e", "--examples", type=int, default=3, help="examples per group")
    p.set_defaults(fn=cmd_queue)

    p = sub.add_parser("status", help="where the cleanup stands")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("open", help="rows nobody has triaged, most signals first")
    p.add_argument("kind", nargs="?", default=None)
    p.add_argument("-n", "--number", type=int, default=15)
    p.add_argument("--signal", help="only rows whose observations mention this")
    p.add_argument("--stale", action="store_true", help="rows whose evidence changed after triage")
    p.set_defaults(fn=cmd_open)

    p = sub.add_parser("show", help="one row, with its triage")
    p.add_argument("id")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("triage", help="record a decision about a row")
    p.add_argument("id")
    p.add_argument("--tag", required=True, choices=core.TAGS)
    p.add_argument("--do", required=True, choices=core.DISPOSITIONS, help="disposition")
    p.add_argument("--severity", default="low", choices=core.SEVERITIES)
    p.add_argument("--note", required=True, help="why this disposition is right")
    p.add_argument("--by", default="")
    p.add_argument("--resolved", action="store_true", help="the work is already done")
    p.add_argument("--expires", default="",
                   help="ISO date after which this decision must be re-confirmed (e.g. a defer)")
    p.set_defaults(fn=cmd_triage)

    p = sub.add_parser("confirm", help="re-affirm decisions after checking the row's change still fits them")
    p.add_argument("ids", nargs="+")
    p.add_argument("--note", required=True, help="why the decision still holds; appended, dated")
    p.add_argument("--expires", default=None,
                   help="new review date; '' clears it; omitted keeps the current one")
    p.set_defaults(fn=cmd_confirm)

    p = sub.add_parser("orphans", help="decisions that no longer match any row")
    p.set_defaults(fn=cmd_orphans)

    p = sub.add_parser("archive", help="list archived decisions; --apply rescans and archives absent rows")
    p.add_argument("--apply", action="store_true")
    p.add_argument("-n", "--number", type=int, default=20)
    p.set_defaults(fn=cmd_archive)

    p = sub.add_parser("expiring", help="decisions past their review date")
    p.set_defaults(fn=cmd_expiring)

    p = sub.add_parser("check", help="the gate")
    p.add_argument("--rescan", "--refresh", action="store_true",
                   help="rescan even if the tree fingerprint is unchanged")
    p.add_argument("--review", action="store_true",
                   help="also fail if any live decision is stale or expired")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("report", help="write a dated run under audit/runs/")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("budget", help="record the current untriaged counts as the ceiling")
    p.add_argument("--lower-only", action="store_true",
                   help="ratchet down only; never absorb new untriaged rows")
    p.set_defaults(fn=cmd_budget)

    p = sub.add_parser("refresh", help="one command: rescan, re-check, regenerate indexes, report")
    p.set_defaults(fn=cmd_refresh)

    args = parser.parse_args()
    if args.fn in NEEDS_CURRENT_ROWS:
        ensure_current()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
