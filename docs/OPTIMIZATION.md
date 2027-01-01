---
status: normative
owns: The optimization loop for kernel and performance work: measure, Amdahl-rank, change one mechanism, operator gate, end-to-end A/B, keep or delete, log one row.
---
# Optimization Loop

**DUODISCOVER is the default search method** (lead decision, 2026-12-17).
One worker tests both the implementation and the cheap benchmark used to rank
variants. The [paired study](ANALYSIS-DUODISCOVER-RESULTS.md) is background;
ordinary optimization does not require two workers or a control branch.

**Goal: close the gap to the best engine on the same hardware with
production-quality output.** Speed comes from algorithmic and matrix-core wins
(WMMA/MMQ GEMMs, flash attention, chunked recurrence, full-step graphs,
fusion, MTP), not from polishing a scalar kernel.

## 1. The loop

For every arithmetic-changing experiment, including replay screens and
held-out comparisons, report cross-arm output differences without rejecting
on them. Use the [production quality gate](EXECUTION-PROFILES.md#4-the-production-quality-gate)
for promotion. Require cross-arm identity only for strict or explicitly exact
comparisons. Keep same-schedule repeatability, ownership and accounting checks
in every mode. A timing pass is not a quality certificate.

1. **Measure the whole workload.** Run the real path (`LLM.generate()` or
   `hipengine serve`) at the target shape, then take a kernel trace (§4).
   Bucket GPU time by stage: projections, experts, attention, recurrence,
   norms, launches/idle.
2. **Rank by gap, not by ease.** For each stage, write down current ms, the
   comparator's ms (llama.cpp, Gufo, or the hardware ceiling in §3), and the
   gap. Work on the largest recoverable gap in request time. Re-profile after
   a win: the next bottleneck may be in a different stage.
3. **State the bet before editing.** One line: stage, mechanism, expected ms
   saved, and that saving as a share of the remaining gap.
4. **Change one mechanism.** Prefer replacing an algorithm (scalar → WMMA,
   sequential → chunked, many launches → one graph) over tuning one.
   Use the search procedure below for variants of that mechanism.

   **Check register pressure before ranking kernel variants.** Compare the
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
6. **End-to-end A/B.** Baseline and candidate in one process or back-to-back
   on the same host, alternating order, at least three measured runs each,
   median reported. A microbenchmark gain must survive the full path. For
   latency-bound or sub-percent microbenchmarks, calibrate the keep floor
   with A/A runs across random memory-placement pads
   (`hipengine.benchmark.aa_calibration`, used by
   `scripts/qwen4exp_moe_owner_ab.py`) and require run agreement plus a fresh
   confirmation set before keeping. Before landing a kernel or dispatch change,
   run `scripts/perf_regression_check.py` against the per-GPU baseline
   (`benchmarks/perf-baselines/<gpu-slug>.json`); refresh it with `--save`
   after an accepted win.
7. **Decide.**
   - **Win**: make it the default in the `fast` plan now. Delete the losing
     route unless rollback or bisection needs it. Promote to `production` at the
     next model-quality gate run (§4.2 of `EXECUTION-PROFILES.md`).
   - **Loss or no change**: delete the code. Create one
     [experiment file](../benchmarks/experiments/README.md). Done.
8. **Confirm the user path selects it.** Check the reported variant and
   fallback reason through `LLM.generate()` or `hipengine serve`. A win the
   default path never selects is not a win.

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
as a speedup. Every candidate still goes through the gates above.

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
   or patch hash, replay version, shape, scores and elapsed time. A sweep is
   one mechanism, not a reset of the three-flat-iteration rule.
3. **Check both ends of the ranking.** Run the real workload on promising
   variants and one randomly sampled correct reject per sweep, if any. Save
   the seed. Compare the same snapshots, shape and execution profile. Check
   which implementation actually loaded, especially across worktrees.
4. **Recheck after each full evaluation.** Use repeated identical runs to
   estimate noise and the [rank test](ANALYSIS-DUODISCOVER.md#how-to-test-fidelity-without-adding-a-production-gate)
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

- **No micro-tweaks while a big gap stands.** If any stage is more than 20%
  behind its comparator, do not spend iterations on changes whose stated
  ceiling is under 2% of end-to-end time.
- **Stop after three flat iterations.** Three consecutive iterations under 1%
  each on the same stage means the mechanism is exhausted. Change mechanism,
  move to the next-largest gap, or report the blocker to the lead.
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

Prefill is compute-bound: a quantized GEMM should reach a large fraction of WMMA
peak (Gufo's shared quantized GEMM sustains ~40.9 TFLOP/s on gfx1151). Decode
at c1 is bandwidth- and launch-bound: count bytes moved and dispatches per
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
| Rejected or neutral candidate | One new [experiment file](../benchmarks/experiments/README.md). No JSON artifact, no worklog entry, no README or CHANGELOG edit. Code deleted. |
| Kept win, ordinary | Commit message with stage, before → after ms, and command. One new experiment file. |
| Kept win that changes a published number | The above plus the benchmark rollup in [`BENCHMARK.md`](BENCHMARK.md) §4. |
| Decision, blocker or handoff the next session needs | One worklog entry (`python3 scripts/worklog.py new`). |

Before trying a mechanism, search `benchmarks/experiments/` and the frozen
ledger `benchmarks/EXPERIMENTS.md` for it. A prior
rejection under a since-replaced gate is worth re-running; one rejected for
speed usually is not.

## 7. Porting from reference repos

`~/amd-gpu-tuning/`, `nano-vllm-amd`, `~/gufo-src/` and llama.cpp are read-only
references. Develop and measure in this tree. When porting an idea, cite the
source file and commit in the commit message; check
`python3 scripts/check_lineage.py --kind kernel --diff stat` before copying
in-tree lineage kernels. Gufo is MIT-licensed, and the lead has approved
porting from it for the Qwen lanes.
