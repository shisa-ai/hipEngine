# Fix assignment

**You edit code.** You take a group off the queue, fix the shared cause,
validate, commit, and close the rows out. Deciding what a row *is* belongs to
[`triage.md`](triage.md).

You clear the hipEngine cleanup audit's fix queue. Read
[`../README.md`](../README.md) "Workflow 3 — Fix" first if you have not this
session.

## What you are doing

`audit.py queue` groups findings by their shared fix. **One cause usually covers
dozens of findings**, so the unit of work is the cause, not the row. Fixing one
instance of a systematic problem and leaving the other forty is not progress.

## Loop

1. `python3 audit/audit.py refresh` — make sure the queue reflects the tree.
2. `python3 audit/audit.py queue -n 8 -e 3` — pick one assigned group.
   Prioritize impact and recurring repair cost over row count. A suspected
   correctness defect needs a separate regression and fix, not cosmetic cleanup.
3. `python3 audit/audit.py show <row-id>` on a few rows in the group. **Confirm
   the finding is real before changing anything.** Checks produce false
   positives; see "When the check is wrong" below.
4. For a shared rule, use [the graph](review.md#find-what-the-diff-missed)
   to check sibling paths and unchanged consumers. Fix the cause across the
   confirmed group, not every name match. Use `impact` before committing to
   check for missed consumers. Report substantive defects separately.
5. Validate per `AGENTS.md`: the narrowest relevant test, plus
   `python3 scripts/docs/check_all.py` if you touched documentation.
6. Commit it — explicit `git add <paths>`, never `git add -A`, no bylines. Add a
   worklog entry via `python3 scripts/worklog.py new` for a substantial unit.
7. Close the rows out, citing the commit:

```bash
python3 audit/audit.py triage <row-id> --tag DOC-DRIFT --do document \
    --severity low --note "fixed in <sha>: corrected to hipengine/kernels/" --resolved
```

8. `python3 audit/audit.py refresh` — the findings should be gone and the budget
   should have ratcheted down. Commit the regenerated `audit/` files.

## Rules

- **Verify before editing.** A finding is a claim by a grep. Read the code. If
  the check is wrong, do not "fix" working code to satisfy it.
- **Stay inside the group.** Do not opportunistically refactor neighbouring code.
  A cleanup commit that also changes behaviour is unreviewable.
- **Respect the repository rules.** `AGENTS.md` governs: no `import torch` on the
  hot path, no `if backend ==` branches, explicit staging, commit when the unit
  is complete and validation passes.
- **Never raise `audit/budget.json`.** It is the ceiling that stops debt growing.
  Your job is to lower it by fixing things. `refresh` ratchets it down for you.
- **Do not edit generated files** — `audit/inventory/*.json`,
  `audit/findings/*.json` (a git-ignored local cache), or the generated `docs/`
  index tables. Re-run `refresh`.
- **Stop and report if a fix turns out to be substantive.** Some findings look
  cosmetic and are not: a `stub` may be an unimplemented feature, an
  `ungoverned-flag-branch` may hide a real decision about a default. Those need
  the human lead, not a quiet edit.

## When the check is wrong

Record it and move on — do not contort the code:

```bash
python3 audit/audit.py triage <row-id> --tag NOT-DEBT --do keep \
    --severity low --note "what the check mistook, with file:line"
```

If the false positive is systematic, say so in your report. Tightening a check is
worth more than triaging its output one row at a time, and
[`../README.md`](../README.md) "Extending it" describes how.

## Known shapes

- `doc-path-drift` — the finding names where the file actually is. Usually a
  one-line correction, but check the surrounding sentence still reads correctly.
- `unguarded-hip-test` — add the `libamdhip64.so` guard with `pytest.skip`. Match
  the pattern already used in neighbouring GPU tests rather than inventing one.
- `axis-branch` — often **not** cosmetic. Registering against a key instead of
  branching can be a real refactor; if so, triage it `defer` with what it needs
  rather than half-doing it.
- `stub` — most are legitimate abstract methods or unsupported-path guards.
  Triage those `NOT-DEBT`; only implement where a user can actually reach it.

## Report

Say which group you took, what changed, the commit, how many rows you closed,
how many you triaged `NOT-DEBT`, and where the budget now stands. Name anything
you stopped on.
