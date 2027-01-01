---
status: normative
owns: Performance experiments, search priorities, end-to-end validation and experiment records.
---
# Optimization Loop

Measure a straightforward change directly. When a sweep benefits from a
cheaper replay, use **DUODISCOVER**: one worker checks both the variants and
whether replay predicts real performance. Use intermediate measurements to
guide a structural redesign. The [paired study](ANALYSIS-DUODISCOVER-RESULTS.md)
does not require extra workers or a control branch for ordinary searches.

**Goal: close the gap to the best engine on the same hardware with
production-quality output.**

## 1. The loop

For every arithmetic-changing experiment, including replay screens and
held-out comparisons, report cross-arm output differences without rejecting
on them. Use the [production quality gate](EXECUTION-PROFILES.md#4-the-production-quality-gate)
for promotion. Require cross-arm identity only for strict or explicitly exact
comparisons. Keep same-schedule repeatability, ownership and accounting checks
in every mode. A timing pass is not a quality certificate.

1. **Measure the whole workload.** Run the real path (`LLM.generate()` or
   `hipengine serve`) at the target shape. Reuse relevant traces or profile
   when the bottleneck or route is uncertain (§4).
   Bucket GPU time by stage: projections, experts, attention, recurrence,
   norms, launches/idle.
2. **Rank opportunities.** Estimate recoverable request time relative to
   implementation cost and uncertainty. Compare stage time with llama.cpp,
   Gufo or a hardware ceiling (§3) where useful. Reassess after a win.
3. **State the hypothesis.** Name the mechanism and the metric it should
   move. Label estimates and unknowns.
4. **Isolate the effect.** Prefer one mechanism at a time. Develop coupled
   changes together when needed; compare the combination to the original
   incumbent and isolate contributions when that would change the decision.

   **Check resources for finalists or suspected occupancy problems.** Compare the
   compiled baseline and candidate on each target GPU across affected model
   geometries and row counts, especially at dispatch boundaries. Record vector
   and scalar register counts (VGPR/SGPR), shared memory (LDS) and private
   scratch bytes. Check for fewer resident waves even with zero scratch. If
   scratch grows, inspect the generated instructions for spills. Fewer registers
   alone are not a win: extra loads or recomputation can cost more than they save.

   Retained PM4 replay requires zero private scratch and no dynamic stack.
   Check the [compiled kernels](../tests/test_gpu_few_row_kernels_fit_registers.py)
   and confirm replay actually ran. The [Flash-Next mixer](../benchmarks/experiments/2026-12-30-qwen4-mixer-registers-k2560-usGKbI9E8zid.md)
   spilled at two rows and above even though the smaller Qwen4 geometry fit.
5. **Operator gate.** Check the kernel against the float64 reference within its
   precision class
   ([`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md) §4.1). Seconds, not hours.
   When a kernel's error sits near its class bound, run the fresh-input soak
   (`scripts/operator_gate_soak.py`) and report the tightest margin and
   per-run failure probability.
6. **Confirm a win end to end.** Alternate arms on the same host, with a
   warmup and at least three measured runs each. Compare medians and spread.
   Use separate processes for different profiles or process-wide settings.
   For latency-sensitive or marginal effects, measure baseline against itself
   (A/A), require agreement and confirm on fresh runs. For sub-percent
   microbenchmarks see [BENCHMARK.md](BENCHMARK.md) §2. A noisy tie is not a win.

   Cover the changed path and protected workloads. Use relevant groups of
   `scripts/perf_regression_check.py --only <prefix>` where they exercise it;
   run broader coverage for shared changes or periodic checks. Investigate
   alarms against a matched parent. Refresh baselines deliberately, never to
   clear an unexplained miss.
7. **Decide.** Keep a repeatable, operator-correct arithmetic win in `fast`
   pending §4.2 of [EXECUTION-PROFILES.md](EXECUTION-PROFILES.md). Continue a
   promising unfinished design under §2. At the end of an investigation remove
   losing experiments and temporary toggles; retain required fallbacks. Record
   outcomes under §6. By campaign close promote each retained `fast` win
   or record the blocker, evidence and clearing command.
8. **Confirm public selection.** Check the actual variant and fallback reason
   through `LLM.generate()` or `hipengine serve` with `fast` selected for a
   `fast` win. After promotion confirm the unset production default too.

### Diagnose the gap before choosing a mechanism

Confirm the selected kernel, fallback and actual call shapes in the trace.
A long prompt may reach a projection in small pieces. A short follow-up may
attend to a long history. Pick the question that explains the measured gap:

- **Too little parallel work?** Count tiles and estimate how many workgroups
  can run together given register and local memory use. Check for a nearly
  empty final round. Before widening calls, compare time per useful row and
  peak scratch across sizes. Test short tails separately from full batches.
- **Repeated work?** Follow a buffer from writer to readers. Count conversions,
  copies and repeated reads of unchanged history. Include other consumers and
  the cost of keeping a packed copy live. For routed work, compare useful and
  padded rows using real per-expert counts.
- **Exposed waits?** Identify which result the next operation actually needs.
  Replay recorded routes to estimate how much host planning delays the request.
  Only try overlap if independent work can cover that wait.

Before a costly rewrite, use a cheap diagnostic when it can change the decision.
For example, time a replay without weight conversion to estimate what eliminating
it might save. Check that the compiler retained the loads and products. If the
probe changes other work, it cannot isolate that cost. Label invalid-output
probes as diagnostics only: never rank them as candidates or report their timing
as a speedup.

### DUODISCOVER: check the benchmark as well as the code

Fix host, weights, profile, prompts, concurrency, timer boundaries and
held-out regression limits before editing. Match drafting and report actual
prompt counts, templates and cached tokens across engines. Use the same input
IDs to isolate kernels. Keep the evaluator outside candidate edits. For MoE,
preserve expert counts and routing locality; repeating one token changes both.

1. **Choose the mechanism and replay together.** Name the target workload,
   protected shapes and the traffic, cache state and dispatch costs the replay
   preserves or omits. Time it against a full run. For a single candidate or
   when building and checking a replay costs more than it saves, measure
   directly. Record that choice with the bet.
2. **Bound the sweep.** Specify legal variants before running them. Apply the
   operator gate to each before ranking. In local scratch record the snapshot
   or patch hash, replay version, shape, scores and elapsed time.
3. **Check both ends of the ranking.** Run the real workload on promising
   variants and one randomly sampled correct reject per sweep, if any. Save
   the seed. Compare the same snapshots, shape and execution profile. Check
   which implementation actually loaded, especially across worktrees.
4. **Check whether pruning works.** Compare with measurement noise. For
   larger searches use the [rank test](ANALYSIS-DUODISCOVER.md#how-to-test-fidelity-without-adding-a-production-gate)
   on resolved comparisons. Fewer than six resolved states means untested.
   Do not spend runs just to reach six. If the replay misses a meaningful win
   or its ranking fails validation, stop pruning with it. Repair and recalibrate
   it or evaluate directly. Recheck when the workload or mechanism changes.
5. **Keep only real wins.** A replay score never replaces end-to-end A/B,
   route confirmation or the production quality gate. Run the full model gate
   on the exact promotion candidate, not on every variant. Rerun if the
   implementation changes. Record missed winners and whether setup, sampling
   and rechecks saved time. Keep raw traces local; use §6 for durable records.

## 2. Ceiling and pivot

- Prefer large actionable gaps. Cheap, shared, cumulative or prerequisite
  improvements can be worth pursuing at any size.
- Keep incomplete work isolated from shipped paths. Set a time or work budget,
  next step and expected signal, such as fewer conversions before fusion.
  Intermediate steps may be slower. Do not count them as wins.
- Reassess when the budget expires or repeated attempts fail to move the
  predicted metric beyond measured variation. Check the bottleneck and
  alternatives. Continue with a new hypothesis or measurable structural
  progress and a renewed budget; otherwise pivot or conclude. No fixed number
  of attempts proves exhaustion.
- **Escalate, don't grind.** If a large win is blocked by a rule rather than by
  physics or correctness, stop and tell the lead which rule, the measured win,
  and the operator-gate result. Do not route around it with micro-tweaks.

## 3. Hardware ceilings

| | Radeon 8060S (gfx1151, Strix Halo) | Radeon Pro W7900 (gfx1100) |
| --- | --- | --- |
| CUs | 40 (RDNA3.5, wave32) | 96 (RDNA3, wave32) |
| FP16/BF16/INT8 WMMA | 59.4 TFLOP/s | 123 TFLOP/s |
| FP32 vector | 14.9 (29.7 with ideal dual issue) TFLOP/s | 61.3 TFLOP/s |
| Memory | 256 GB/s peak; ~221–234 GB/s measured | 864 GB/s peak |
| Cache | 2 MiB L2, 32 MiB MALL | 6 MiB L2, 96 MiB Infinity Cache |

Measure which limit applies at the target shape. Compare compute throughput,
bytes moved, launch costs and synchronization waits. Dense prefill may be
compute-bound; c1 decode often depends on memory bandwidth and dispatches per
token. The 32 MiB MALL makes small repeated matrices look unrealistically fast
in microbenchmarks; measure with full-model traffic.

Deeper references, read when the stage calls for it:
[`reference/ROOFLINE-gfx1151.md`](reference/ROOFLINE-gfx1151.md),
[`ROOFLINE.md`](ROOFLINE.md) (W7900),
[`RDNA3-TUNING-GUIDE.md`](RDNA3-TUNING-GUIDE.md) (techniques),
[`LESSONS-LEARNED.md`](LESSONS-LEARNED.md) (build and runtime gotchas),
[`KERNELS.md`](KERNELS.md) (catalog and path map).

## 4. Measuring and profiling

- **Confirm ROCm is alive:**
  `python3 -c "import ctypes; ctypes.CDLL('libamdhip64.so'); print('hip OK')"`
  and `rocminfo | grep -E 'Name:|gfx'`.
- **Kernel trace:** prebuild JIT kernels outside the profiler, then profile
  with a cached build so `rocprofv3` never spawns `hipcc`:
  ```bash
  hipcc --version > /tmp/hipcc-version.txt
  export HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipcc-version.txt
  python3 <workload>                       # warm the JIT cache
  HIPENGINE_REQUIRE_CACHED_BUILD=1 rocprofv3 --kernel-trace \
    --output-format csv -d /tmp/trace -- python3 <workload>
  ```
  Add `--hip-runtime-trace` to see graph launches, copies and host gaps.
- **gfx1151 shares a power and thermal budget between CPU and GPU.** Two
  kernels can tie in isolation but differ under sustained load if one path
  needs more CPU work (for example, busy-waiting or submitting launches).
  Compare warmed runs in alternating order with the same background load.
  Check CPU use alongside GPU clocks, power and temperature where available.
  Confirm the ranking end to end without the profiler, which adds CPU work.
- **Host wrappers:** use the committed gfx1151 and W7900 wrappers for anything
  that ends up in `benchmarks/README.md`. Host, queue-policy and harness
  details are in
  [`reference/BENCHMARK-HARNESS-NOTES.md`](reference/BENCHMARK-HARNESS-NOTES.md).
- **MTP:** profile the leaf process, never the suite parent
  (`scripts/mtp_verifier_rocprof.py`).

## 5. Anti-gaming

A number tuned to the inputs being measured is invalid. Never branch on prompt
text, token IDs or fixture identity. Acceptance and speculative speed use the
full category suite with heldouts, and MTP speedups need a true no-MTP AR
baseline from the same protocol. Details:
[`BENCHMARK.md`](BENCHMARK.md) §3.

## 6. What gets written down

| Outcome | Record |
| --- | --- |
| Concluded mechanism or sweep | One [experiment file](../benchmarks/experiments/README.md) summarizing decisions. Keep samples local. No separate commit, JSON or worklog per probe. |
| Kept win, ordinary | Include stage, before → after, command, host, model and profile in the commit. |
| Kept win that changes a published number | The above plus the benchmark rollup in [`BENCHMARK.md`](BENCHMARK.md) §4. |
| Decision, blocker or handoff the next session needs | One worklog entry (`python3 scripts/worklog.py new`). |

Before trying a mechanism, search `benchmarks/experiments/` and the frozen
ledger `benchmarks/EXPERIMENTS.md` for it. Revisit a rejection when the gate,
compiler, hardware, workload, implementation or evidence changes. Name what
changed so the next search need not repeat the same experiment.

## 7. Porting from reference repos

`~/amd-gpu-tuning/`, `nano-vllm-amd`, `~/gufo-src/` and llama.cpp are read-only
references. Develop and measure in this tree. When porting an idea, cite the
source file and commit in the commit message; check
`python3 scripts/check_lineage.py --kind kernel --diff stat` before copying
in-tree lineage kernels. Gufo is MIT-licensed, and the lead has approved
porting from it for the Qwen lanes.
