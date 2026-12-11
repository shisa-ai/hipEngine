---
status: current
owns: Usage and limits of the offline engineering audit starter.
---
# hipEngine engineering failure audit starter

This is a **read-only, offline history collector**. It is not integrated into hipEngine's existing audit framework and it has not been run on the real repository. It reads commits reachable from a selected ref, extracts changes by category and keyword leads, and records exact commit IDs for follow-up. Keyword counts are not defect counts or model attribution. Merge diffs are first-parent diffs and may duplicate branch changes.

## Run

```sh
python3 collect.py --repo /path/to/hipEngine --ref main \
  --since '2026-09-29T00:00:00+09:00' \
  --until '2026-11-28T23:59:59+09:00' \
  --output ./hipengine-audit-evidence
```

The dates use inclusive calendar dates as a convention; change them to an exact rolling 60-day timestamp interval if desired. Requires Python 3.9+ and Git with `--since-as-filter`. No third-party packages. Prefer an output directory outside the repository. No writes to Git history, no GPU, no external network.

Outputs:
- `manifest.json`: scope, pinned head, enumeration and processing counts, errors, search-rule counts.
- `commits.jsonl`: all enumerated commit metadata, file-level change counts, keyword hit counts.
- `leads.jsonl`: candidate commit/rule pairs and limited changed-line excerpts.

The collector does not parse benchmark schemas, resolve historical worklog identifiers or evaluate correctness. Follow up leads with `git show SHA`, `git blame`, `git log -S`, `git log -G`, `git bisect`, actual worklog blobs, and benchmark artifacts. Keep raw exports local until you have reviewed them for secrets. A model name in a commit or file is a mention, not attribution. Historical logs and session traces are needed for rigorous attribution and cost accounting. Inspect all commits or a random stratified sample, not merely flagged ones, to measure recall.

## Incident record

Use one JSON record per logical failure, not per corrective commit. See `incident.example.json`. Preserve unknowns as null; do not score missing evidence as success or failure. Record a minimal bad/good reproducer and whether a proposed detector catches the bad case without rejecting the good case. Record actual worklog evidence and exact result paths, not just commit titles.

## Suggested first controls

1. Route/phase engagement, finite outputs, exact work denominator; validate raw evidence outside the authoring agent.
2. Real public API wiring tests and explicit option reachability; fake dependencies only at hardware boundaries.
3. Impact-derived test selection, full CPU suite, independent red/green replay for critical regressions.
4. Hot-path operation budgets after warmup and process cleanup checks.
5. New execution restrictions: negative and positive controls, distinguish unsupported capability from unmeasured performance. Warnings and review by default; do not introduce runtime certificate allowlists.
6. Historical replay of confirmed failures, paired with correct controls, and separate reporting of false-positive blocks.

This starter deliberately does not modify CI, impose policy, or assert that existing checks are absent. Integrate into the existing audit and worklog systems after inspecting them.
