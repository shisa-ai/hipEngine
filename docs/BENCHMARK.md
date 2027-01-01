---
status: normative
owns: What a published benchmark number carries, anti-gaming, measurement statistics, and the benchmark rollup.
---
# Benchmarks

Rewritten 2026-12-11 (lead decision). Host wrappers, server accounting rules,
standard workloads, the artifact schema and harness gotchas are in
[`reference/BENCHMARK-HARNESS-NOTES.md`](reference/BENCHMARK-HARNESS-NOTES.md).
The quality gate is in [`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md).

This file binds **published numbers**: rows in `benchmarks/README.md`, the root
README, model cards and other retained public results. For progress reports
to the lead and commit messages, give the command, host and model, distinguish
measurements from estimates and state the scope. Record a mechanism or sweep
in one [experiment file](../benchmarks/experiments/README.md).

## 1. What a published number carries

A compact JSON artifact under `benchmarks/results/` with:

- model (path, revision or fingerprint) and quant;
- workload shape: prompt and output length, concurrency, KV policy, warmups;
- execution profile and variant-manifest hash;
- host identity, GPU, ROCm and `hipcc` versions;
- source commit and dirty state;
- the exact command;
- results with units (prefill tok/s, decode tok/s, peak GiB);
- output sanity: finite logits, and greedy output reproduced across repeats.

A valid capture can still time an incorrect implementation. Finite outputs,
repeatability and agreement between two schedules cannot rule out a shared
bug. Keep the timings for investigation. For changed arithmetic, link the
[quality evidence](EXECUTION-PROFILES.md#4-the-production-quality-gate) for
the measured plan before claiming a production speedup. Do not use a KL or
top-1 cutoff to discard the run or to authorize the claim.

The shared provenance collector (`hipengine_artifact_provenance`) fills most of
this. Two hosts of the same architecture are independent: never present their
rates as before → after unless one same-host protocol measured both.

## 2. Statistics

- End-to-end: one warmup, three measured runs, median reported, with min/max.
  Stdev above 5% of the median needs a named cause or more runs.
- Microbenchmark: about 50 warmup and 200 measured iterations.
- A/B: alternate arms on one host in one measurement session. Use separate
  model-owning processes for different profiles or process-wide settings.
- Sub-percent microbenchmark keeps: derive a noise floor from A/A runs across
  random placement pads, twice the worst measured A/A median deviation. Require
  the candidate median gain above that floor, run agreement and fresh
  confirmation (`hipengine.benchmark.aa_calibration`). No universal minimum.
  `stack` means consistent positive readings inside noise: retain the patch
  locally for a bounded combined test against the original incumbent. Do not
  claim or ship an individual speedup on that evidence.
- If a result beats the roofline or a comparator by more than 2× in either
  direction, suspect the measurement before publishing.

## 3. Anti-gaming

A benchmark measures the engine. Tuning to the measured inputs is **invalid**
and never a win.

- No code that detects prompt text, token sequences, candidate-ID patterns or
  fixture identity and changes behavior.
- Acceptance, sampling quality and other prompt-sensitive metrics use the full
  category suite `benchmarks/prompts/mtpbench-code-general-ja.jsonl` (`code`,
  `general_en`, `general_ja`, `mixed_ja_en`), with the heldouts
  `code_markdown_table`, `general_en_explain`, `general_ja_explain` and
  `mixed_ja_en_review`. A single prompt is a smoke input only.
- An MTP or speculative speedup needs a true no-MTP AR baseline from the same
  script, prompts, sampling and timing window. A verifier-derived `off` row is
  not one.
- Judge speculative gains on delivered speed and the matched true-AR ratio.
  In `scripts/gguf_mtp_category_bench.py`, predeclare measured absolute noise
  with `--compare-tok-s-tolerance` and `--compare-ratio-tolerance` (default
  zero). Protect full, held-out and category speed across all listed budgets.
  Draft acceptance is diagnostic unless the objective explicitly includes it
  (`--compare-guard-acceptance`, `--compare-acceptance-tolerance` in fraction
  units). Check applicable latency and quality constraints separately.
- Greedy selection stays greedy. Do not weaken
  `tests/test_unit_gguf_mtp_bench_metrics.py::test_select_topk_tokens_is_pure_argmax_no_prompt_specific_rerank`.
- When gaming is found, strip the code and mark every row that cited the
  number `INVALID`.

Server rows count tokens from hipEngine's own accounting, not from
re-tokenized text. The rules are in the harness notes.

## 4. Rollup

When a published number changes:

1. Add or update the structured measurement record under
   `benchmarks/registry/measurements/` with its artifact, workload, commit,
   date, release and dependency selectors.
2. Run `python3 scripts/bench_tables.py --write`, then `--check`, to regenerate
   the compact freshness table in `benchmarks/README.md` and the detailed
   freshness/release-rate tables in `benchmarks/STATUS.md`. Do not hand-edit
   generated blocks.
3. Run `python3 scripts/sync_benchmark_readme.py --write`, then `--check`.
4. Add one dated line to `benchmarks/CHANGELOG.md`: model, quant, workload,
   old → new, delta, artifact.

Run `python3 scripts/bench_status.py` for a live summary including local changes.
Use `--since REF` to isolate impact since a release, `--details` for configurations,
`--model NAME --explain` for examples, or `--paths` for every match. `--all`
includes history. JSON includes the measurement identity and matching paths.
`bench_tables.py --write` uses only the target commit and its ancestors. A
measurement from a separate branch stays `UNKNOWN` in the snapshot even if
that branch exists locally. `--check` needs the target's Git history to replay
the snapshot. `bench_status.py` can also compare local branches and dirty paths.
Refresh flags are not performance regressions. For the operational refresh
procedure and environment/version capture, follow
[`reference/BENCHMARK-REFRESH-CHECKLIST.md`](reference/BENCHMARK-REFRESH-CHECKLIST.md).
See also [`campaigns/BENCHMARK-FRESHNESS.md`](campaigns/BENCHMARK-FRESHNESS.md).

A record must name a commit that others can fetch, and a rebase or amend replaces
commits. Run `python3 scripts/commit_refs.py install-hooks` once per clone:

- **After a rebase or amend**, `post-rewrite` replaces the old hashes in
  `benchmarks/`, `docs/` and `TODO.md` and regenerates the tables. Commit the edits.
- **Before a push**, `pre-push` stops records that name an unpublished commit.
  `commit_refs.py fix` finds the replacement in the clone that rebased. Elsewhere,
  name it: `commit_refs.py fix OLD=NEW`.

If the rebase also changed code that a row depends on, the record lists it in
`rebased_paths` and the row reads `REFRESH` or `REVIEW` until it is measured again.

Follow [`HOWTO-README.md`](HOWTO-README.md) Rule 0. The rollup covers numbers
in existing generated cells only. Other changes need a specific lead request.

## 5. Capacity questions

For "does it fit at context X", use the allocation probe
`scripts/gguf_capacity_probe.py` first (minutes). Run a full-prompt point only
to confirm a bound the probe found. See `benchmarks/HARNESSES.md`.
