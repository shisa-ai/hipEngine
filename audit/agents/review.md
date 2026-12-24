# Periodic ownership review

**Read-only, on the lead's request.** Review one production behavior independently
of the implementation. Return a report. Do not run `audit.py refresh`, write
triage decisions, change budgets or fix the code during review.

## Pick a claim to challenge

Pin the base and candidate commits, subsystem and review budget. Name the
observable rule and what would disprove it. For example: “A waiting command
keeps its queue place until it starts or retires. A second admission during
the handoff at capacity one would disprove that.” Read the current
[ownership map](../../docs/ARCHITECTURE.md#subsystem-map) and relevant contract.

## Find what the diff missed

From the repository root, set `BASE` and `TIP` to the two revisions. These
examples cover a server review; substitute the affected path and symbols.

```sh
git diff --stat "$BASE..$TIP" -- hipengine/server tests
git log --oneline "$BASE..$TIP" -- hipengine/server
python3 scripts/code_graph.py impact "$BASE..$TIP" --top 10
```

Use a checkout of `TIP` for the following queries. They read the working tree,
not the revision range. Choose the ones that test your claim.

```sh
python3 scripts/code_graph.py fields SamplingParams
python3 scripts/code_graph.py contracts hipengine.server
python3 scripts/code_graph.py key static_intent_allowed
python3 scripts/code_graph.py state _GenerationBatcher
python3 scripts/code_graph.py hotspots hipengine.server
```

Read the relevant unchanged consumers, not just the edited functions. Check
at least one path independently of the ranking: follow a registration, a
fallback, a teardown caller or an alternate model implementation. A graph
match may refer to another type; a missing edge may be dynamic dispatch.
Test mentions do not prove coverage. For a large range, repeat `impact` on
the commit that introduced the decision.

## Try to break the claim

Follow a request from the public entry point to the actual operation and
cleanup. Pick the strongest applicable counterexample rather than running a
fixed matrix.

| Suspected problem | Challenge |
| --- | --- |
| Silent field loss | Vary one field between otherwise identical rows. Check batching, copies, cache reuse and restore. Does an explicit request run or receive a named refusal? |
| Competing sources of truth | Change capability or group width after planning. Compare the original intent, fresh admission, actual dispatch and client report. |
| Shared state | Alternate incompatible users, retire one and reuse its slot. Check the surviving request against isolation and verify overlap actually occurred. |
| Ownership gap | Pause between release by one owner and acquisition by the next. Race submission, cancellation or timeout. Check capacity, cleanup and whether abandoned work runs. |
| Partial publication | Fail before and after commit, including response formatting. Check visible tokens, terminal counts, neighbor isolation and whether recovery has a valid undo. |
| Repeated maintenance cost | Trace a recent rule change across commits. Identify which independent copy had to be repaired later and which owner could eliminate that obligation. |

Use [targeted tests](../../docs/TESTING.md#test-the-handoff) or a temporary
probe outside the checkout. Prefer a reproducible interleaving to a long
stress run. Check the assertion would fail if the intended mechanism were
bypassed. For a suspected regression, compare the same probe on the candidate
and an appropriate ancestor with equivalent inputs. Distinguish pre-existing
failures from regressions and missing hardware from passing coverage.

## Report and stop

Lead with the highest-impact confirmed failure. For each finding give the
contract, `file:line` or symbol, trigger, expected and observed behavior,
reproduction command or steps, affected paths and smallest regression test.
Name the owner that should fix it. Separate source-only concerns and untested
paths from reproduced defects. If none reproduced, say what you tried and
what remains unverified.

Recommend restructuring only when it removes a demonstrated failure mode or
repeated edit. Explain why a smaller local fix would not suffice. Group related
examples by cause; discard style-only observations and raw graph scores.
Stop at the agreed boundary. Hand off confirmed defects separately from
cleanup rows; cite an existing row ID if one applies. A broader investigation
needs its own scope.
