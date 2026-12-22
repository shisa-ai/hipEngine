---
status: current
owns: Plan and acceptance criteria for structured benchmark evidence, freshness tracking, selective refresh planning, and generated benchmark tables.
---
# Benchmark freshness and selective refresh

Status: 2026-12-22. Initial implementation started. The campaign covers the
benchmark-data and freshness item in `TODO.md`. It replaces manual freshness
judgement with structured measurements, dependency-aware status, and generated
tables.

## Problem

Published benchmark rows are expensive to refresh and are spread across
hand-edited Markdown and result artifacts. A release needs to know:

- which numbers were measured, on which commit, host, model, quant and workload;
- which numbers are still valid after later code changes;
- which measurements are affected and need a rerun;
- which measurements only need review or a short confirmation;
- what a refresh would cost before running it.

A file-level check is too broad (a helper rename invalidates every table) and a
commit-only check is too narrow (a release tag can contain code that changes a
measured path). Freshness is therefore derived from the measurement record,
the target commit, and a declared dependency map.

## Principles

- Measurements are immutable facts. A release may cite an older measurement
  when the relevant inputs are unchanged; it must not rewrite the measured
  commit to look like the release commit.
- Measurement date, source commit, first release containing it, and freshness
  status are separate fields.
- Freshness is computed against a target commit and is never stored as truth in
  a measurement record.
- A status is per benchmark and host, not per model. Standard rates, MTP,
  DFlash2, concurrency, prefix caching and quality have different triggers.
- Ambiguous shared changes produce `REVIEW`, not an automatic full refresh.
- Documentation, worklog and result-only changes are inert. Unrecognised
  execution paths are conservatively relevant.
- Tables shown in `benchmarks/README.md` and the root README are generated.
  The root README keeps its current compact prose and links to
  `benchmarks/README.md`; detailed freshness and history live in the benchmark
  report.

## Data model

`benchmarks/registry/measurements/*.json` holds one record per published
measurement. Each record carries:

- stable id, model, quant, model family, benchmark kind and host;
- measured date, measured commit, first release tag containing the commit;
- workload (prompt/output tokens, context, concurrency, cache and KV policy);
- result values with units and variability where available;
- the canonical artifact path and key, plus the exact command when recorded;
- dependency selectors: refresh paths and review paths;
- optional quality/validation evidence and notes.

`benchmarks/registry/benchmarks.json` defines benchmark kinds and default
dependency selectors. Selectors are repo-relative globs. A changed path that
matches a refresh selector yields `REFRESH`; a match only on a review selector
yields `REVIEW`; no match yields `UNCHANGED`. A matching dirty working-tree
path prevents a clean `UNCHANGED` result.

Initial statuses:

| Status | Meaning |
| --- | --- |
| `MEASURED` | Target commit equals the measured commit and inputs match. |
| `UNCHANGED` | Relevant execution paths and configuration are unchanged since measurement. |
| `REVIEW` | Potentially relevant change; inspect or run a short confirmation. |
| `REFRESH` | Relevant implementation, default or workload path changed. |
| `MISSING` | No matching measurement exists for a requested model/benchmark. |
| `UNKNOWN` | Provenance or dependency data is insufficient to decide. |
| `HISTORICAL` | Superseded protocol or configuration retained for reference only. |

Age is reported separately and affects scheduling priority, not validity.

## Implementation phases

### Phase 1 — inventory, registry and live status (initial implementation)

- [x] Define the measurement record and benchmark dependency catalog.
- [x] Import the current release-rate artifacts into structured records and
      keep legacy result artifacts as linked evidence.
- [x] Provide `scripts/bench_status.py` with human and JSON output, per-model
      and per-benchmark filters, and `--explain` to show the changed paths
      responsible for a status.
- [x] Provide `scripts/bench_tables.py` to generate the compact freshness
      table in `benchmarks/README.md` and the detailed freshness and
      release-rate tables in `benchmarks/STATUS.md`, with `--write` and
      `--check`.
- [x] Add date, release and commit context to `benchmarks/README.md`; keep the
      root README block synchronized through the existing script.
- [x] Add unit tests for classification, glob matching, dirty-tree handling,
      table rendering and stale-table detection.
- [x] Add table generation and synchronization to the publish checklist and
      publish workflow as a check that the tag's published tables match the
      registry.
- [x] Cache glob compilation and immutable git commit/diff lookups so status
      and table checks run in under a second after the first lookup.

### Phase 2 — selective refresh planning

- [ ] Group work by host and model to avoid repeated weight loads.
- [ ] Estimate duration from prior measurements and expose a budget filter.
- [ ] Prioritize headline/release rows, recently optimized models, missing
      coverage, and representative shared-path checks.
- [ ] Emit a plan with reasons and artifact reuse opportunities.

### Phase 3 — execution provenance

- [ ] Record resolved execution profile, kernel variants and selected
      speculative route with new measurements.
- [ ] Use executed dependency fingerprints to narrow future diffs beyond
      path-level selectors.
- [ ] Add a short-confirmation workflow distinct from a full published
      measurement.

### Tracking fixes and output scope

- [x] Separate deterministic snapshot checks from advisory live impact at publish.
- [x] Check source commits and medians. Keep machines, ROCm stacks, modes and
      workloads separate. Preserve ties; use explicit supersession for NemoChonk.
- [x] Include the gfx1151 speculative rates without claiming paired speedups.
- [x] Keep Git availability local to each run; persist only bounded full-SHA diffs.
- [x] Default to host summaries. Show configurations and reasons on request;
      `--since REF` isolates impact, not freshness since measurement.
- [x] Narrow Qwen4 GDN matches and treat cross-backend family matches as review.

### Phase 4 — representative workloads and migration

- [ ] Migrate remaining hand-edited benchmark tables to generated blocks.
- [ ] Refresh concurrency, prefix-cache and coding-agent workloads so they are
      representative rather than merely old.
- [ ] Define the first release manifest that lists direct versus carried-forward
      measurements.

## Acceptance for the initial implementation

Given the committed release-rate records and a target commit:

1. `bench_status.py --all` lists every imported measurement with its last tested
   date, release, measured commit, host, benchmark and computed status.
2. `--paths` identifies the exact changed paths and whether each is refresh
   or review relevant.
3. A docs-only commit leaves relevant measurements `UNCHANGED`; a change to a
   model's generation path yields `REFRESH`; a shared ambiguous path yields
   `REVIEW`.
4. `bench_tables.py --write` deterministically updates generated blocks;
   `--check` fails on hand edits or registry drift.
5. `sync_benchmark_readme.py --check` continues to pass and the root README
   remains unchanged except for synchronized generated blocks when requested.
6. Publish validation runs the table generator and synchronization check
   without modifying a tagged release.

## Non-goals for the first cut

- No database service, GPU run, or full historical import.
- No automatic performance claim update from a new artifact without a
  published measurement record.
- No attempt to infer semantic impact inside a changed function; ambiguous
  changes remain `REVIEW` until dependency fingerprints exist.
