---
status: current
owns: January 2027 audit of optimization restrictions, evaluator migration, and handoff for the detached Hy4 searches.
---
# Let more implementations reach a fair test

**Be permissive about what we investigate. Be rigorous about what we ship.**

The 2027-01-01 review of `main` at `71cce20bd` found that superseded
numerical checks could still end a search before anyone measured request
speed or answer quality. The lead approved removing those vetoes and making
validation proportional to the decision. This campaign records the evidence;
[optimization](../OPTIMIZATION.md), [execution profiles](../EXECUTION-PROFILES.md),
[testing](../TESTING.md) and [benchmarks](../BENCHMARK.md) own the rules.

## Where a different decision was possible

The local `hy4-flash/p512-over-parity` log had 35 completed iterations:
11 keeps, 23 reverts and one skip. Four reverts stopped at the old divergence
limits before timing the candidate end to end. The times recorded for the
unchanged control are not candidate times.

| Iteration | Hy4 Flash Q4_K_M experiment on the ZBook | Top-token matches |
| --- | --- | ---: |
| 6 | [FP16 attention](../../worklog/entries/20261129T163318.639647Z-lhl-hy4-attention-fp16-screen-264665.md) | 640/640 |
| 22 | [One activation component for expert down](../../worklog/entries/20261130T161956.382535Z-lhl-hy4-down-component-screen-8e9849.md) | 1,245/1,248 |
| 27 | [Two attention-gate planes](../../worklog/entries/20261130T185157.732367Z-lhl-hy4-attention-gate-planes-24e775.md) | 1,248/1,248 |
| 30 | [Project keys rather than queries](../../worklog/entries/20261130T194847.571192Z-lhl-hy4-key-side-6b1e06.md) | 1,248/1,248 |

Projecting keys cut projection, rotation and scoring time by 27.9–29.8% on two
captured layers. This excluded weight expansion and upload, used 864 MiB of
expanded weights and covered only the first full chunk. The experiment left
an unanswered question, not a proven speedup. Compare with today's selected
route before rebuilding it. Later [single-component and matrix changes](../../benchmarks/EXPERIMENTS.md)
already cover parts of the other ideas. In contrast, iterations 7 and 20 found
wrong answers, including a [factual regression about INT4](../../worklog/entries/20261130T112146.506854Z-lhl-hy4-score-task-regression-b8921e.md).
Do not erase those findings or infer quality from token matches.

The December 16 [matrix-attention comparison](../../benchmarks/results/2026-12-16-gfx1151-hy4-matrix-prefill-quality.json)
had 98.66% top-1 agreement, below the former 99% floor. Gold-text loss
improved by 0.000403 nats/token, retrieval stayed at 16/16, and three repeats
matched. The [production check](../../worklog/entries/20261215T181114.846092Z-lhl-hy4-matrix-prefill-591feb.md)
records 155.46 → 233.25 prefill tokens/s for 8,192 tokens on the ZBook and
separate task and isolation evidence. This is evidence for judging the outcome,
not for assuming that all four rejected candidates would have passed.

## Dated decisions inside the architecture plan

The follow-up review found 2,508 lines of [campaign history](PLAN-OPTIMIZATION-HISTORY.md)
inside the normative roadmap. At `71cce20bd`, `docs/PLAN.md:2168` applied a
maximum KL of 0.05 and line 3558 forbade reruns. The move preserves the
observations and leaves the phase estimates in the plan. Reconsider WPF-H1
through H4 against present hardware and bottlenecks; the old veto alone
neither rules them out nor establishes a win. A file fingerprint identifies a
measurement, never eligibility to run.

A product feature can ship enabled without making unqualified arithmetic the
default. Measure `fast` explicitly, qualify a combined plan at the end of the
batch, then confirm default dispatch. Shipping first and rolling back on a
failed quality check would expose users to an unverified change.

## Other sources of friction

| Finding at the audit revision | Decision and verification |
| --- | --- |
| The Gemma screen rejected a near-tie flip in 100 rows at maximum KL ≈ 5e-11. The gold-text calculation on the same synthetic logits passed. Qwen and the shared teacher evaluator also made drift binding. | Separate diagnostics from exact contracts. Exercise near ties, nonfinite results, wrong routes and broken repeats. Keep old results reproducible. |
| A single candidate run could report determinism. The quality runner loaded both profiles in one process despite process-wide settings. A better mean could still mask a failing category in prose. | Isolate model arms. Separate partial runs from gate results. Require complete repeat coverage and both likelihood limits. Keep tasks and ownership separate. |
| A 2% ceiling excluded small opportunities, including the [transposed GDN prototype](../../benchmarks/EXPERIMENTS.md#L108). Three small changes could exhaust a stage by decree. Immediate deletion penalized multi-step designs. | Rank by recoverable request time, cost and uncertainty. Allow isolated, bounded work in progress. Reassess stalled ideas. Confirm winners against the original incumbent. |
| A [proxy ranking](../ANALYSIS-DUODISCOVER-RESULTS.md#search-progress-and-costs) reversed a pair. The study did not establish net savings for every search. | Check proxies when pruning. Use direct evaluation when cheaper. Profile the actual bottleneck rather than assuming all prefill is compute-bound. |
| In a synthetic GGUF speculative comparison, all categories sped up from 83.33 to 90.91 tokens/s, yet lower code draft acceptance alone failed the guard. One absolute tolerance covered unlike units. | Judge delivered speed and matched true-AR ratio with predeclared noise allowances. Report acceptance; keep explicit research objectives, protected categories and heldouts. |
| [NextN](../../worklog/entries/20261230T084934.608230Z-lhl-nextn-plain-prefix-c767eb.md) and [Glimmer](../../worklog/entries/20261230T073811.057888Z-lhl-glimmer-fast-gfx1151-157587.md) saw unrelated GPU alarms after sustained load. Matched controls cleared them. A [table freshness failure](../../worklog/entries/20261230T001513.398543Z-lhl-glimmer-live-blocks-204207.md) also surfaced in unrelated unit work. | Match checks to changed paths. Investigate failures against the parent; fix introduced regressions. Refresh baselines separately, with comparable hardware and compiler metadata. |
| Secondary guides prescribed retired thresholds, the docs index sent readers to superseded instructions, and evidence requirements conflated updates with publication. | Point to one authority per decision. Record a sweep once, retain raw traces locally, reserve rollups for published numbers. Allow shape specialization through the registry. |

The screen examples use synthetic fixtures, not model benchmarks. The audit ran
147 focused tests and five documentation checks. Neither the number of checks
nor the 33 single-experiment-only commits among 1,026 non-merge commits in
`bed1e51b7..71cce20bd` measures developer time saved.

## Hy4 handoff

- `pursue-optimizations/run-20261121-080258` ended its recorded work at 181
  iterations on November 23. Its last two measurements use different ratios.
  Preserve the log; do not use it as a comparable performance series.
- `hy4-flash/p512-over-parity` last recorded a 0.7036 ratio on December 3 and
  started an unmeasured expert-group ordering experiment. Its prompt verifier
  predates the quality rewrite. At audit time `hy4-flash` (`4ea482fe3`) was
  2,539 commits behind `main` with no unique commits. Preserve local work.
- On December 13 [two orders](../../worklog/entries/20261213T130233.341460Z-lhl-hy4-single-expert-0dd087.md)
  measured `fast` at 263.69/263.13 versus pinned llama.cpp at 246.06/245.97
  prefill tokens/s. [Promotion](../../worklog/entries/20261213T231213.106488Z-lhl-hy4-production-95208e.md)
  followed. Neither this nor a different host's rates proves the saved goal's
  two independent clean **production** wins.

For a fresh comparison, pin the source and manifest, ZBook performance mode,
Nace shards, llama.cpp `b7c3f5da`, four saved input-ID cases, one request,
512 input and 33 greedy output tokens, context 1,024, warmup and three repeats.
Check the device route and decode variation. Compute the geometric mean of
per-case median prefill ratios twice independently; each must exceed one for
that goal. Check whether the pending ordering idea still applies. Do not resume
an obsolete verifier or silently change an approved objective mid-run. This
campaign changes development policy, not loop state or engine defaults.
