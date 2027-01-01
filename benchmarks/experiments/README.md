# Optimization experiments

Before trying a mechanism, search new entries and the [frozen ledger](../EXPERIMENTS.md) from the repo root:

```sh
rg -i 'mechanism' benchmarks/experiments benchmarks/EXPERIMENTS.md
```

Create one file per concluded mechanism or sweep, kept or not. Summarize the
range tested, winners, misses and reason for stopping. Keep raw samples local.
Replace `split-k` with a short slug.
`mktemp` adds a random suffix so independent runs can use the same date and slug.

```sh
entry=$(mktemp "benchmarks/experiments/$(date -u +%F)-split-k-XXXXXXXXXXXX.md")
printf '%s\n' "$entry"
```

Use one line per distinct decision in that file, with the ledger fields:

```text
Date | Model / host | Stage | Mechanism | Measured | Gate | Decision | Ref
```

Include units, the operator gate (`pass`, `fail`, or `n/a`), the profile kept
or reason rejected, and a command or evidence reference. See the
[optimization loop](../../docs/OPTIMIZATION.md#6-what-gets-written-down).

Stage just the entry with `git add -- "$entry"`. Don't update an index, this
README or the frozen ledger. For corrections and re-screens, create a new
entry and cite the earlier one in `Ref`.
