---
status: current
owns: Planned two-host gfx1151 comparison of the existing optimization loop and a fidelity-checked search process.
---
# DUODISCOVER: two-host optimization pilot

**Planned, not launched.** Does checking a cheap benchmark's predictions help
one worker deliver a faster correct engine in the same elapsed time? Compare
one optimization on two gfx1151 systems. The [research note](../ANALYSIS-DUODISCOVER.md)
explains the hypothesis. This pilot changes neither production policy nor the
[standard loop](../OPTIMIZATION.md).

## Freeze before launch

The coordinator fills this record on `main` before either worker starts. Use
the resulting commit as the common base and record its hash in both run logs.

| Decision | To record |
|---|---|
| Single target | Choose one measured high-gap stage common to both hosts. Candidates: quantized dense prefill or routed-expert prefill. Pin allowed files and mechanism scope. |
| Workload | Model and shard checksums, quant, profile, prompt set, token counts, concurrency, seeds, primary end-to-end time in ms and timer boundaries. Reserve unseen prompts and nearby shapes for replay. |
| Protocol | Exact host wrapper, public API, profiling, test and quality commands; warmups, cache policy, comparator and regression limits. Keep the evaluator outside the editable scope. |
| Machines | Host IDs, memory configuration, firmware, power limits, ROCm/compiler, OS, queue settings and background load. Match settings where possible. |
| Resources | Same worker model, reasoning settings, tools, context, token/spend cap, elapsed deadline, intervention and outage rules. One fresh worker per arm. |
| Decision threshold | Minimum worthwhile relative time saving and per-host repeatability floor from baseline runs, fixed before seeing candidates. |

Run the unchanged baseline repeatedly on each idle host, using the same warmup
as final replay. Record median, spread and selected route. Resolve unstable
clocks, competing work or different bottlenecks before proceeding. Randomly
assign one host per arm and save the assignment. Obtain launch approval.

## Independent searches

Create separate branches from the frozen commit, each in its own checkout.
Give both workers the same task, baseline data and constraints. Give only B
the extra search instructions below. Do not share live findings, caches,
patches or conversation history. Log any crossover or human intervention.

| Arm | Branch | Instructions |
|---|---|---|
| A: control | `duodiscover/control` | Follow the frozen optimization playbook as usual. Existing screens and sweeps remain available. No mandatory proxy tracking. |
| B: modified | `duodiscover/yardstick` | Follow the same playbook plus the search procedure below. Charge all replay design, tooling and calibration to B's budget. |

Start the clocks together. Count planning, coding, compilation, failed attempts,
measurement and retries. Neither worker gets extra time for setup or a late
candidate. Serialize GPU measurements per host. Keep the same gap, pivot,
operator, end-to-end and route checks in both arms. A sweep explores parameters
within one mechanism; it does not reset the three-flat-iteration rule.

### B only: test the benchmark as well as the code

1. Choose a mechanism and a cheap replay together. State what traffic, shapes
   and dispatch costs it preserves. Measure elapsed cost against full evaluation.
2. Run bounded sweeps of legal variants. Check correctness before ranking.
   Record candidate hash, replay version, score and time in local scratch.
3. Confirm promising candidates on the real workload. For each sweep with
   rejected but correct variants, randomly sample one for a full check as well.
   Record the seed and any missed winners. Never keep a proxy-only gain.
4. After each full check, compare rankings for matched snapshots under the same
   replay and workload. Use the [noise and rank test](../ANALYSIS-DUODISCOVER.md#how-to-test-fidelity-without-adding-a-production-gate).
   Keep untested results provisional. If a validated ranking fails with enough
   evidence, stop using it. Rebuild and recalibrate or evaluate directly.
   Report when the test lacked enough data or cost more than it saved.

## Freeze and replay on both hosts

At the deadline, each worker nominates one committed, end-to-end confirmed
revision, or the unchanged base if none qualified. Record the exact hashes
before revealing results. No tuning after freeze. The coordinator runs the
same independent verification outside both search budgets.

- On **each** machine, build and warm base, A and B separately. Use all six
  orderings of the three builds once in randomized order, one measured run per
  build per block. Save raw times locally and report medians and paired spread.
- Repeat on the reserved inputs. Confirm the intended variant and fallback
  reason through `LLM.generate()` or `hipengine serve`. Apply the same
  [operator and model-quality checks](../EXECUTION-PROFILES.md) to both finalists.
  Report failures or missing evidence separately. Neither qualifies as a win.
- Compare within hosts. For each block compute `100 × (base_ms − arm_ms) / base_ms`
  and B's advantage `100 × (A_ms − B_ms) / A_ms`. Report median block contrasts
  and ranges per host. Never compare A on one machine with B on the other.

Call a pilot advantage only if the faster finalist passes all checks, improves
on base and beats the other eligible result beyond both preset thresholds on
both hosts without a held-out regression beyond limits. If a finalist fails,
report which arm delivered a usable change without claiming a speed comparison
against invalid code. Report ties, missing data and host reversals explicitly.

## Comparison report

Write `docs/ANALYSIS-DUODISCOVER-RESULTS.md` on `main` after replay. Link it
here. Include the frozen record, commands, hashes and a row per host and workload
for base, A and B. Follow [benchmark policy](../BENCHMARK.md) for published results.

Compare time to first confirmed gain, best confirmed time over elapsed time,
correct candidates per hour, failed attempts, full evaluations and total cost.
Use the same passive timing records for both arms. Separate build, screening,
full evaluation and other work; mark missing data unknown. For B include proxy
cost ratio, resolved states, rank reversals, invalidations and missed winners.
Explain which decisions changed because of the proxy and whether it paid back
its setup cost. Recommend retaining, revising or dropping the extra process.

Cross-host replay tests the **code**, not whether a different worker or search
host would discover it again. One run per arm cannot isolate luck or individual
process changes. Before generalizing, repeat with fresh workers, swapped host
assignments and another comparable target. Keep any integration of the two
solutions separate from the comparison.
