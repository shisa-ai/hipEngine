---
status: normative
owns: The optimization loop for kernel and performance work: measure, Amdahl-rank, change one mechanism, operator gate, end-to-end A/B, keep or delete, log one row.
---
# Optimization Loop

Rewritten 2026-12-11 (lead decision). This is the whole playbook for kernel
and performance work. It replaces the earlier evidence-and-promotion rules,
which made agents spend most of their turns on gate bookkeeping and sub-1%
tweaks ([analysis](ANALYSIS-OPTIMIZATION-GAP.md)).

**Goal: close the gap to the best engine on the same hardware with
production-quality output.** Speed comes from algorithmic and matrix-core wins
(WMMA/MMQ GEMMs, flash attention, chunked recurrence, full-step graphs,
fusion, MTP), not from polishing a scalar kernel.

## 1. The loop

1. **Measure the whole workload.** Run the real path (`LLM.generate()` or
   `hipengine serve`) at the target shape, then take a kernel trace (§4).
   Bucket GPU time by stage: projections, experts, attention, recurrence,
   norms, launches/idle.
2. **Rank by gap, not by ease.** For each stage, write down current ms, the
   comparator's ms (llama.cpp, Gufo, or the hardware ceiling in §3), and the
   gap. Work on the largest gap.
3. **State the bet before editing.** One line: stage, mechanism, expected ms
   saved, and that saving as a share of the remaining gap.
4. **Change one mechanism.** Prefer replacing an algorithm (scalar → WMMA,
   sequential → chunked, many launches → one graph) over tuning one.
5. **Operator gate.** Check the kernel against the float64 reference within its
   precision class
   ([`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md) §4.1). Seconds, not hours.
6. **End-to-end A/B.** Baseline and candidate in one process or back-to-back
   on the same host, alternating order, at least three measured runs each,
   median reported. A microbenchmark gain must survive the full path.
7. **Decide.**
   - **Win**: make it the default in the `fast` plan now. Delete the losing
     route unless rollback or bisection needs it. Promote to `production` at the
     next model-quality gate run (§4.2 of `EXECUTION-PROFILES.md`).
   - **Loss or no change**: delete the code. Add one row to
     [`../benchmarks/EXPERIMENTS.md`](../benchmarks/EXPERIMENTS.md). Done.
8. **Confirm the user path selects it.** Check the reported variant and
   fallback reason through `LLM.generate()` or `hipengine serve`. A win the
   default path never selects is not a win.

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
| Rejected or neutral candidate | One row in [`../benchmarks/EXPERIMENTS.md`](../benchmarks/EXPERIMENTS.md). No JSON artifact, no worklog entry, no README or CHANGELOG edit. Code deleted. |
| Kept win, ordinary | Commit message with stage, before → after ms, and command. One `EXPERIMENTS.md` row. |
| Kept win that changes a published number | The above plus the benchmark rollup in [`BENCHMARK.md`](BENCHMARK.md) §4. |
| Decision, blocker or handoff the next session needs | One worklog entry (`python3 scripts/worklog.py new`). |

Before trying a mechanism, grep `benchmarks/EXPERIMENTS.md` for it. A prior
rejection under a since-replaced gate is worth re-running; one rejected for
speed usually is not.

## 7. Porting from reference repos

`~/amd-gpu-tuning/`, `nano-vllm-amd`, `~/gufo-src/` and llama.cpp are read-only
references. Develop and measure in this tree. When porting an idea, cite the
source file and commit in the commit message; check
`python3 scripts/check_lineage.py --kind kernel --diff stat` before copying
in-tree lineage kernels. Gufo is MIT-licensed, and the lead has approved
porting from it for the Qwen lanes.
