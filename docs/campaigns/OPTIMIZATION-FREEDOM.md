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

## Retest queue

Start Laguna S 2.1 `UD-Q2_K_XL` on the W7900 with a fresh production trace.
The [H8B packet](../../benchmarks/results/2026-08-03-gfx1100-laguna-q2-xl-scoped-activation-pack-reuse-production.json)
measured **440.893 tok/s** on a fixed **512-token prompt**, not 4,096 input
tokens. Context capacity was 4,096. Match the recorded input IDs, one HIP queue,
BF16 KV and warmed resident weights. Exclude setup from both arms, record
actual dispatch and time to first token, and recheck the public path.
The older `laguna_prefill_profile.py` labels its input Q4_K_M, so do not use
that label for the W7900 file. The [matched trace](../archive/LAGUNA-PARITY-STATUS.md#remaining-leverage-ranked)
ranks Q5_K first by excess time. If the trace still looks similar, start with
**H3 IQ3/IQ4**, then H1 Q5_K. The July comparisons showed smaller peak drift
for H3 (maximum KL 0.373028 versus 4.162014 for H1), and keeping IQ4 exact
left the H3 maximum at 0.372917. That gives us an IQ3-only experiment to
check first. Drift helps choose where to investigate. It does not predict a
quality pass. Rerank if today's trace differs.

| Candidate and July packet | July natural-prompt prefill, control → candidate (tok/s) | August H8B excess kernel time vs llama.cpp | First check |
| --- | ---: | ---: | --- |
| [H3 IQ3/IQ4 selected down](../../benchmarks/results/2026-07-29-gfx1100-laguna-q2-xl-iq3-iq4-source-mmq-rejected.json) | 152.276 → 181.556 | 119.303 ms | Include the actual routed experts. Isolate IQ3 by leaving IQ4 exact. |
| [H1 Q5_K × Q8_1 matrix multiply](../../benchmarks/results/2026-07-29-gfx1100-laguna-q2-xl-q5-k-source-mmq-rejected.json) | 151.252 → 203.862 | 172.115 ms | Include activation packing and reuse across all eight roles. Test the declared activation quantization against the matching reference. |
| [H2 full-tile attention](../../benchmarks/results/2026-07-29-gfx1100-laguna-q2-xl-source-flash-attention-rejected.json) | 152.087 → 156.219 | 93.837 ms | Use the finite whole-tile implementation, not the nonfinite stream trial. Check global and sliding-window layers with live KV spans. |
| [H4 Q6_K F16 + rocBLAS](../../benchmarks/results/2026-07-30-gfx1100-laguna-q2-xl-q6-k-f16-rocblas-rejected.json) | 151.784 → 158.205 | 58.652 ms | Include dequantization, all six shapes, workspace peak and release. |

These were wins against **July** controls, not against H8B. The August column
is a component gap, not projected savings. The [old runtime paths were removed](LAGUNA-prefill.md#L3237).
Check which primitives still exist before restoring any wiring. Test candidates
separately. Before promotion, verify operator accuracy, gold-text likelihood,
long history, task answers, repeatability and ownership on the actual plan.
Do not infer quality from the old 576-row comparisons or sum the gains.

Other candidates to check against today's selected routes:

- **Qwen3.6-35B-A3B `UD-Q3_K_M`:** retry the original 16-lane
  [Q8 reduction](../ROOFLINE.md#1213-q8-decode-faster-kernels-with-a-different-reduction-order).
  The RX 7900 XTX result was a 34–55% reduction in three kernel times, not
  a measured decode gain. The exact-order rewrite was slower on all three.
  Check the original arithmetic and investigate the logit changes before
  making a request-level claim.
- **Inkling 2 Mini `UD-Q4_K_M`:** the [W7900 fast run](../../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-fast.json)
  recorded code-category p90 KL 0.02982 versus the old 0.020 limit. All
  non-drift checks passed. Compare today's `production` against a candidate
  changing only the Q8-dot experts. Keep graph replay, KV, attention and
  prompt processing matched. Plain `fast` also changes those settings.
  `inkling2_decode_pairs.py run ... --execution-profile fast` compares route flags
  within one profile, not the two plans. Use the [Inkling commands](INKLING2-MINI-GGUF-EXECUTION.md#commands-and-decision-rules)
  for the control, then alternate `inkling2_decode_bench.py` runs in separate
  processes at 47/575/2,057 input tokens and 128 outputs. Confirm the actual
  experts, compare public requests, then check gold texts and tasks including
  code. No direct win against current production has been established.
- **Qwen4Exp on gfx1151:** the [layer-2 grouped Q5_K trial](../../worklog/entries/20260831T060658.393488Z-lhl-qwen4exp-p1-layer2-reopened-535dc2.md)
  won all 20 p512 pairs. The [old transition KL miss](../../worklog/entries/20260831T065604.250278Z-lhl-qwen4exp-layer2-profile-rejected-e7b66c.md)
  warrants a model check, not a ban. Confirm this is not already the selected implementation.
- **Glimmer on W7900:** test any surviving draft projection changes as a group
  against the current incumbent. The [follow-up](#follow-up-review-and-checks)
  rules out counting overlapping schedules as independent savings.
- **Hy4 Flash on the ZBook:** first revisit [key-side projection](#where-a-different-decision-was-possible)
  including expansion and memory. Keep known wrong-answer cases in the evaluation.
- **Dense IQ and EVIE:** use the [route checks](#route-checks) and labeled
  retrieval comparison below. Neither has an established production gain here.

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

## Follow-up review and checks

- **Small gains.** The [Glimmer draft projection experiment](../../benchmarks/experiments/2026-12-29-glimmer-draft-product-Kxl1eRvd3YrZ.md)
  won all six integrated passes on the W7900. Its first median gain was
  0.29577%, below the fixed 0.30% floor. Reverse order gave 0.31567%. The
  [follow-up](../../benchmarks/experiments/2026-12-29-glimmer-conv-in-pair-WlwssgaYHPzB.md)
  did try a combination. The summary does not give the raw A/A pairs, so
  the new rule cannot certify an individual win retroactively. Use measured
  noise and `stack` for consistent but unresolved gains. Confirm the combined
  patch against the original incumbent.
- **Task losses.** The [task comparator](../reference/MODEL-EVALS.md) now
  returns `unclear` on a first loss beyond the allowance. Inspect the replies,
  freeze an independent sample and count both. A repeated loss outside the
  pooled allowance fails. If the combined loss exceeds the allowance but the
  second sample does not confirm it, freeze a third independent sample. The
  pooled result over all three decides. Unclear results cannot promote a plan.
  Matching llama.cpp on the same file supports review, not an automatic pass.
- **Controls.** The regression checker now separates host and GPU and checks
  compiler provenance before comparing or merging measurements. A busy ZBook
  blocked `--save`. On an idle trusted control, run `uv run python
  scripts/perf_regression_check.py --pci-id 0000:c3:00.0 --save` and rerun
  without `--save`. Do not infer a host for old rows.
- **Non-text quality.** The [EVIE scorer](../model-cards/MODEL-EVIE.md)
  compares retrieval against labeled pages overall and by group. Four live
  FP16 fixture checks passed on the ZBook. The fixture has no multi-page
  relevance set. Reconsider faster arithmetic on independently labeled inputs
  before promoting it. Speech and forecasting need held-out outcomes for
  their own tasks, not a text gate or a tolerance copied from a previous run.

### Route checks

`fast` now inherits Qwen4Exp production selections. On the ZBook 8060S,
`LLM.generate()` with Flash-Next UD-Q4_K_XL and `execution_profile="fast"`
selected `fast` and set `verify_gr_decode_rows`, `dense_f16_pair_enabled` and
`routed_f16_work_queue` on both generator and runner. This verifies binding,
not verifier throughput or a new arithmetic win.

The [dense-IQ overrides](../REFACTOR.md#r0540--retest-dense-iq-slot-overrides-on-each-backend)
are keyed by file type and preset, then by layer slot, not by a literal
filename. Their original divergence readings do not establish a quality loss.
The following probe removes them only in the candidate worker:

```bash
uv run python scripts/quality_gate.py --model /models/gguf/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --backend hip_gfx1151 --probe-iq-unpin decode --limit 1 --no-retrieval \
  --max-sequence-length 2048 --repeats 1 --output /tmp/iq-decode-screen.json
```

On the ZBook the strict reference recorded `gemv_bf16_bf16_out` and the
modified production candidate recorded `local32_gemv_bf16_bf16_out` for IQ3_S.
The candidate's negative log likelihood was 0.0009155 nats/token higher on
**one** 310-token answer (screen exit 3, not a quality verdict). This
checks the probe, not the effect of the pins alone. Compare again with
`--reference production` to isolate the change. Check matching slot lists
and actual owners, including multi-row verification separately. Repeat decode
on gfx1100 and check `--probe-iq-unpin prefill` there. All override runs are
screens. Before deleting pins, test the actual replacement with no probe,
including operator accuracy, gold texts, tasks, ownership and public speed.

## Strict-teacher tool inventory

At the audit revision, `rg -l hard_gates_passed scripts` found 20 scripts.
The stored field reproduces an old envelope. A complete screen does not
certify the model. In `scripts/` the consumers break down as follows:

- `execution_profile_gdn_calibration.py` and `qwen4exp_q8_wmma_layer_bisect.py`
  reproduce historical calibration and drift boundaries only.
- `execution_profile_gguf_{batch_route,dense_pair}_gate.py` report the old
  reading. `execution_profile_q8_wmma_prefill_layers_gate.py` preserves the old
  claim fields separately from measurement validity. `vibevoice_asr_compare_logits.py`
  characterizes a single recording.
- `execution_profile_gguf_{c1_route,c1_threads,fp16_state,fp16_state_batch,int8_direct_prefill}_gate.py`,
  `execution_profile_q8_mmq_plane_gate.py`, `qwen38_{c8_p2_q5_planar_dp4a_numerics,c8_p4_q6_dp4a_numerics,production_ar_gate,q4_verifier_numerics}.py`
  and `qwen4exp_layer2_profile_gate.py` screen finite, repeatable captures.
  Explicitly exact comparisons and route/state requirements still bind.
- `gguf_arbitrary_c_lifecycle.py`, `gguf_prefix_reuse_gate.py` and
  `q8t16_batch_route_perf.py` check the scenario or timing prerequisites.
  They cannot infer answer quality from a KL limit. Keep ownership checks.

`execution_profile_gate.py` writes a v2 diagnostic decision. The validator
still checks v1 artifacts under their own rules. Use `--exact` for Gemma
self-comparison. Qwen long-context retrieval and repeated-state checks still
bind even when the round-off comparison differs.

### Screens outside the original inventory

Searching only for `hard_gates_passed` missed separate decisions in JSON and
CLI exit codes. Check the caller and the final artifact, not just the function
that computes drift.

- `inkling2_profile_gate.py` and `yue2_ar_replay.py` exit 3 on a completed
  screen. Both set `diagnostic_only: true` and `promotion_qualified: false`.
  A missing or invalid capture still fails. Check Inkling's control, isolation,
  repeat, route and known-answer results. For YuE2, check whether a repeat was
  requested and use [held-out audio outcomes](../model-cards/MODEL-YUE2.md#correctness-and-evidence-gates)
  for quality.
- Gemma and PARO reports retain historical drift numbers for comparison.
  They do not certify a plan. For WMMA and integer projections, compare the
  actual operator output with a reference using the same operands and final
  conversion. Keep exact layout, route and repeat checks separate from drift.

### Laguna reruns and older comparison tools

For a [Laguna retest](#retest-queue), pass a fresh `--output` path. The
chunk, grouped-down, F16 WMMA and publication scripts default to **tracked
July results**. Check the model, backend, quant label and selected kernels:
the old gfx1151 Q4_K_M setup is not the W7900 `UD-Q2_K_XL` control.

| Question | What the result establishes |
| --- | --- |
| Can we use the capture? | `laguna_target_ar_bench.py` checks the Poolside distribution against its own first token and requires finite, matching vocabulary shapes. The candidate may rank another token first. Chunk prefill, grouped down and DFlash consume `capture_valid`, not the old agreement threshold. |
| Did the operator compute the intended result? | `laguna_f16_wmma_screen.py` and `laguna_root_probe.py` compare against float64 products. The root probe also checks the device argmax against its own logits. A shape or operator check cannot qualify a model. |
| Did the comparison meet its stated contract? | `laguna_grouped_down_category_bench.py` requires the matching shape evidence where applicable, valid teacher rows and deterministic repeats. Exact modes still require identical output. `laguna_matrix_chunk_bench.py` reports drift separately from its exact output, state, routing, cleanup and timing checks. A failed exact comparison is not a verdict on different arithmetic. |
| Did timing justify a claim? | No. Target AR, chunk prefill, grouped down, matrix chunk and DFlash category runs return `timing_screen` or `failed_screen`. Even exit 0 has `diagnostic_only: true`, `performance_claim: false` and `promotion_qualified: false`. Inspect `timing_gate` separately where present. DFlash can pass the paired comparison and miss its speed target. The chunk regression uses two arms that agree despite a wrong top token and KL 54 against the teacher. |
| Can we publish or promote? | No Laguna screen grants promotion. `laguna_prefill_production_publication.py` only reconstructs the schema-1 gfx1151 comparison, including its rejected matrix run. Exit 3 means historical reproduction. It rejects schema-2 category screens and never issues a new speed claim. Use [benchmark policy](../BENCHMARK.md) for new measurements and [execution profiles §4](../EXECUTION-PROFILES.md#4-the-production-quality-gate) for promotion. |

**Other historical comparisons.** The llama.cpp C++ matched-context tool and
its Python driver, the GGUF bridge and the Q8 KV sweep retain their old JSON
verdicts. A successful exit can mean only that the comparison ran. Conversely,
the older [K1 KV and GDN recipes](../reference/TESTING-RECIPES.md),
`gguf_prefill_chunk_boundary_gate.py`, `qwen35_08b_cumulative_semantic.py`,
the Qwen3.6 MTP2 C1/C2 packets and `qwen38_b2_retention.py` can still report
failure solely on historical drift limits. Use those verdicts to reproduce
the original experiments, not to stop a new search. Check input history,
finite values, repeats, isolation and task failures separately. This inventory
does not claim that every historical tool now uses the same exit codes.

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
