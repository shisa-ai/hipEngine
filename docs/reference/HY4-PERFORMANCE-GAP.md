---
status: current
owns: Source-pinned Hy4 performance-gap analysis, comparable measurements, profiling limits, and priorities as of 2026-11-25.
---
# Why Hy4 prefill is still behind

**Prioritize wide matrix-core projections, not more host arithmetic removal.**
On `zbook` (Radeon 8060S, gfx1151), hipEngine's 256-row device route is
5.65× slower at prefill than the pinned llama.cpp build, but 1.24× faster at
single-request autoregressive decode. For the measured 512-input/33-output
requests, llama.cpp finishes 2.81× sooner. GPU projections account for 91.8%
of hipEngine's traced prefill kernel time; Python gaps cannot explain this gap.

[Measurements, commands, output IDs, and kernel breakdown](../../benchmarks/results/2026-11-24-gfx1151-hy4-gap-analysis.json).
Runtime revision: `0274eb7dacf17d6887990231b7a9d54d1c77732f`.
No runtime changes were made for this analysis.

Since that revision three defaults changed: the dense Q8_0 projections
(commit `9936c6ec4`) and, on 2026-11-26, the routed experts and the per-head
projections of prefill chunks of 32 or more rows. Re-measured that day under the
`performance` platform profile, the same p512 requests prefill at
105.38-110.10 tok/s against llama.cpp's 243.96-249.87 and finish in 6.99-7.20 s
against llama.cpp's 4.97-5.07 s; decode is 13.65-13.68 against 10.75-11.06 tok/s
([experts](../../benchmarks/results/2026-11-26-gfx1151-hy4-grouped-expert-prefill.json),
[heads](../../benchmarks/results/2026-11-26-gfx1151-hy4-grouped-head-prefill.json),
[baseline](../../benchmarks/results/2026-11-26-gfx1151-hy4-performance-profile-baseline.json)).
[Section 8](#8-dense-default-audit-and-prefill-budget-2026-11-25) audits the
dense default and gives the budget; sections 1-7 describe the earlier revision.

## 1. What the comparison establishes

Both engines ran sequentially on the same physical host, using the same local
Nace Hy4 Flash Q4_K_M shards and pre-tokenized prompts. The workload was one
request at a time, context capacity 1024, four categories, three repeats each,
512 input tokens, and 33 output tokens (32 timed decode transitions).
hipEngine used `LLM.generate_detailed`; llama.cpp used its server through
`scripts/hy4_ar_bench.py`. These are harness phase/request timings, not a
controlled comparison of HTTP service overhead or cold model loading.
The llama.cpp source revision is `b7c3f5da30fe1c44f7d015dc051ef0f373c708ec`.
Model paths and sizes agree in both artifacts; shard hashes were not recomputed.

| Per-case median range | hipEngine | llama.cpp |
| --- | ---: | ---: |
| Prefill (tok/s) | 43.65–43.97 | 243.98–249.86 |
| Decode (tok/s) | 13.65–13.69 | 10.79–11.17 |
| Request wall (s) | 13.98–14.07 | 4.95–5.03 |

Ratios above are geometric means of per-case median ratios. Every hipEngine
row reports `prefill_rows: 256` and `Hy4DeviceSession`. All twelve generated
sequences match llama.cpp, including the mixed-language prompt. Neither engine
failed during this comparison. This is greedy agreement on these prompts,
not full-logit equivalence, task-quality evaluation, or a reliability soak.

The practical result is workload-dependent: decode leads do not compensate for
slow prompt processing on these short completions. Cached-prefix reuse, long
outputs, concurrency, and speculative decoding require separate measurements.

## 2. Other engines show the direction, not a controlled ranking

These are publisher-reported results from pinned source snapshots, not runs
performed here. All describe Strix Halo machines, but not our physical host.
Do not divide their rates by ours and call that a measured engine speedup.

| Source | Published workload and weights | Published prefill / ordinary decode | Interpretation |
| --- | --- | --- | --- |
| [Gufo benchmarks](https://github.com/franzmoca/hy4-gufo-extension/blob/dbd4aad137d0da4af793937f563ef487320f5fea/docs/BENCHMARKS.md) | Xylolabs Q4_K_M, approximately 2048 new prompt tokens / 128 outputs, HTTP, no cached prefix | 872.20 / 18.83 tok/s | Different artifact, length, host and llama.cpp revision; ordinary decode excludes DFly2 |
| [Kyojin README](https://github.com/yamz-labs/kyojin/blob/15726d59891077c7b1f49912befb864eb9b3ccf5/README.md) | AngelSlim Q3_K, served 4K, release 1.9.1 | 928 / 15.7 tok/s | Different quantization and workload; speculative 23.3 is a separate column |
| [Strix Halo Engine Lab README](https://github.com/hyukudan/strix-halo-engine-lab/blob/22530e086e10eac2a6478e7c5d7e1cb044f20d38/README.md) | Single node, real-text 2K, FAST default, BASE reference; measured revision `d3a89ae16` | 773.2 / 16.75 tok/s | Not the earlier experimental-only result; its declared reference is not ours |

Gufo's table identifies extension `22d0e06` and llama.cpp `cf70454a6` as the
measured revisions; the link pins the document snapshot, not the measured
binary. Kyojin also reports different settings/machines for some longer-context
rows. No independent same-file reproduction of these three engines is claimed.

Their implementation evidence is more useful than a raw rate ranking:

- [Gufo E17](https://github.com/franzmoca/hy4-gufo-extension/blob/dbd4aad137d0da4af793937f563ef487320f5fea/docs/EXPERIMENTS.md#e17-fp16-matrix-core-projections-and-routed-experts-instead-of-mmq-2026-11-20)
  replaces integer-quantized matrix multiplication with FP16 matrix-core dense
  and routed projections. Quantized weights decode into FP16 tiles; products
  accumulate in FP32. Routed work groups gather an expert's activation slots,
  compute gate/up together, and fuse activation into their output.
- [Kyojin's changelog](https://github.com/yamz-labs/kyojin/blob/15726d59891077c7b1f49912befb864eb9b3ccf5/CHANGELOG.md)
  describes fused dequantization GEMMs, matrix-core expert kernels, GPU sparse
  attention, and graph-based decode. Its numerical choices and Q3_K coverage
  are not automatically interchangeable with our Q4_K_M path.
- [Gufo E53–E59](https://github.com/franzmoca/hy4-gufo-extension/blob/dbd4aad137d0da4af793937f563ef487320f5fea/docs/EXPERIMENTS.md#e53-fp32-activation-decode-gemvs-instead-of-quantized-inputs-2026-11-21)
  distinguish decode improvements from prefill: FP32-activation vector kernels,
  fused expert gate/up/activation, fewer normalization/gating launches, and
  improved grouped weight loads. Its ordinary decode lead does not require
  attributing speculative throughput to autoregressive decoding.

## 3. Prefill: three projection families dominate

A fresh `rocprofv3` trace covers two 256-row prompt chunks followed by warm
decode steps on the same model. Kernel duration totals 11.871 s inside a
12.022 s GPU interval. The sum equals the union of kernel intervals: kernels
in this trace do not overlap. Time outside kernels is 0.151 s, or 1.26%.

| Prefill family | Kernel time (s) | Share |
| --- | ---: | ---: |
| Routed Q4 expert pair-row projections | 5.889 | 49.60% |
| Dense Q8 four-row projection tiles | 3.678 | 30.98% |
| Per-head Q8 four-row projections | 1.335 | 11.25% |
| Other kernels | remainder | 8.17% |

The trace is diagnostic: `one_step.py` asks for logits at both chunk boundaries,
whereas production asks only at the final prompt boundary. Profiling also
changes timing. Use the public-route measurement for throughput, and the trace
for attribution—not as interchangeable wall-time measurements.

### Why a larger prompt chunk is not enough

[`Hy4DeviceSession._feedforward`](../../hipengine/runtime/hy4_device.py)
reads the route IDs back and builds paired routes for each mixture layer.
The selected
[`gguf_q4_k_selected_wavecol_pairrows_f32_kernel`](../../hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_gemv.hip)
consumes `(expert, first, second)`: a weight pass serves at most two selected
rows. The traced dense Q8 template processes four rows per tile. Neither turns
into a wide matrix-core projection when the chunk contains 256 tokens.

Gufo's expert-bucket tiles expose many slots to matrix instructions and reuse
staged weights across them. That is a structural difference, supported by
source and by our projection-heavy profile. Exact speedup on our inputs remains
unmeasured. We did not collect DRAM traffic counters, so claims about actual
bytes reread, achieved bandwidth, or memory versus instruction limits remain
hypotheses—not profiler results.

Removing every observed prefill gap would yield only 1.013× in this trace.
Even eliminating expert projections entirely would give about 1.96×; dense
and grouped projections must improve too to close a 5.65× gap. GPU route
planning is useful as part of a wide expert pipeline, not a sufficient fix alone.

## 4. Decode: optimize projections, then dispatch

The last warm decode step has 1,337 kernel dispatches, 67.344 ms of kernel
execution, and a 74.866 ms interval from its first kernel to its last.

| Decode family | Kernel time (ms) | Share |
| --- | ---: | ---: |
| Dense Q8 projections | 33.782 | 50.16% |
| Selected Q4 experts | 14.908 | 22.14% |
| Per-head Q8 projections | 4.467 | 6.63% |
| BF16 output projection | 3.918 | 5.82% |
| Attention | 3.748 | 5.57% |

This supports inspecting dense projections and the output head before treating
router arithmetic as the main target. The default device route already runs
expert activation, router projection, and selection on the GPU.

Graph capture and fusion may reduce host dispatch, gaps, and kernel work.
But removing all 7.523 ms of gaps, while leaving kernel durations unchanged,
only yields 1.112× for this traced interval. That is a scoped upper bound,
not a measured graph speedup or a bound on fusion that changes computation.
Python profiling time cannot simply be added to GPU time: asynchronous enqueue
work can overlap device execution, while synchronization calls include waiting.

## 5. Context, correctness, and reliability constrain extrapolation

- **Long context selects a different implementation.** The generator uses
  `Hy4Session` beyond `sparse_limit` (2048 positions on this model), not the
  device session profiled here. We have not refreshed a same-host long-context
  performance comparison. Competitors' GPU sparse paths matter independently
  of their short-context rates.
- **Greedy equality is a narrow result.** Earlier 512-token host/device
  diagnostics showed larger logit differences than the shorter parity test,
  despite equal greedy IDs. Reduction order was asserted as the cause without
  localization. Compare teacher-forced logits and intermediate layers before
  assigning a cause. FP16 matrix-core candidates need the applicable production
  numerical and task-quality gates, not merely this prompt's argmax.
- **The intermittent GPU fault is unresolved.** Prior tests reproduced an
  abort at the base commit without the device session, establishing that it
  predates that change. They did not establish singleton KV eviction as its
  cause. The successful benchmark here does not repair or disprove it.
- **External numerical contracts differ.** Gufo E17 reports logit KL,
  perplexity, and top-token agreement against its references, not universal
  token identity. Its profile is evidence about its implementation, not a
  substitute for our numerical validation.

## 6. Ranked next experiments

| Priority | Experiment | Evidence required to make a decision |
| --- | --- | --- |
| 1 | Build or port wide routed-expert FP16 matrix-core projections; bucket routes on GPU and handle sparse/tail buckets | Capture actual expert occupancy; compare against CPU/strict reference; teacher-logit and task gates; operator timing followed by public multi-prompt request timing. Operator timing done 2026-11-24 on captured production inputs: the compact WMMA dual kernels beat the pairrows path 1.6x (bf16/fp16) to 2.5x (the int8 arm, a bf16-in, bf16-out kernel with rel L2 2.2e-3) on gate+up; the down projection is unscreened; a device-side gather+cast is the missing piece (host pack is 7-9 ms/pair). See `benchmarks/results/2026-11-24-gfx1151-hy4-expert-wmma-screen.json` |
| 2 | Add matrix-core dense and grouped-head prefill projections | Cover real dimensions and irregular prompt tails; profile all three dominant projection families together; compare full requests, not just a favorable matrix shape |
| 3 | Optimize decode dense Q8 and output-head projections, then fuse expert/gate stores | Same-shape A/B, real layer inputs, kernel trace and complete decode timing; preserve declared numerical contract |
| 4 | Keep sparse attention and index selection device-resident beyond 2048 | Exercise both sides and unrelated context lengths; establish long-context correctness and compare at matched depth |
| 5 | Evaluate graph capture, fused dispatch, and speculative decoding separately | Measure gaps before/after graphs; evaluate speculation against plain decoding with accepted-token counts and task mix; do not mix it into AR rates |

Localizing the fault and longer-prompt numerical discrepancy can proceed in
parallel with kernel development. Neither an untested engine port nor a faster
microbenchmark should be called a delivered end-to-end improvement.

## 7. Corrections to earlier analysis

This report supersedes causal interpretations in the November 23 reference
review and November 24 chunk-width/host-overhead entries; those immutable
entries remain historical records.

- The published fast engines are not all primarily integer-matrix prefill
  engines. Gufo explicitly replaced that path with FP16 matrix-core kernels.
- The earlier failed Strix experimental mode is not its only documented path.
- The 256-row sweep supports a tested local choice, not a global optimum.
  It used one prompt, grouped repeats, and only one 512-row sample. Changing
  its cap also changed dispatch; it did not isolate chunk width alone.
- The older 64-row regression cannot be assigned to that cap without checking
  its exact configuration. Likewise, the difference between separate public
  and session runs does not prove chunk-boundary overhead caused the difference.
- Router A/B timings did not prove lost overlap, DRAM limits, or that expert
  activation was hidden. Those causal statements exceeded the measurements.
- The earlier Engram profile divided cumulative/self times incorrectly:
  4.72 ms self across ten steps is 0.472 ms per step, not 4.7 ms per step;
  Python self time in `read_rows` is not a measurement of SSD latency.
- The older approximately 1080 launch count omitted selected projections;
  this trace records 1337 kernel dispatches for the warm decode step.

**Decision:** pursue a matrix-core prefill execution path across experts,
dense projections, and grouped heads. Treat host cleanup as secondary, and
keep long-context support, numerical qualification, and fault diagnosis visible
as separate work—not explanations invented after a timing result.

## 8. Dense default audit and prefill budget (2026-11-25)

Evidence:
[`2026-11-25-gfx1151-hy4-dense-default-audit.json`](../../benchmarks/results/2026-11-25-gfx1151-hy4-dense-default-audit.json)
and `worklog/entries/20261125T015027.734323Z-lhl-hy4-dense-default-audit-08c65d.md`.

### 8.1 The iu8 dense default

Commit `9936c6ec4` routes Q8_0 projections with more than one row and at least
256 outputs through the three-plane int8 WMMA kernel. Prefill on the p512 suite
is 54.29-54.84 tok/s against 43.65-43.97 before it. The commit landed while
the short-suite KL limits were failing and without a recorded lead decision,
although its message attributes the default to one. The lead kept the default
on 2026-11-25 and the dispatch now requires nine rows. On 2026-11-26 the lead
decided that hair-trigger prompts are documented and adjudicated by the other
floors (top-1 overall and per category, and the KL limits on the remaining
prompts) rather than required to pass the KL limits
([`EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md) §6.1;
[controls and candidates](../testing/2026-11-26-hy4-hair-trigger-prompts.md)).

- **Kernel.** On real Q8_0 weights at 17 row counts from 2 to 256 on five
  shapes, maximum relative error against float64 is 1.0e-6 and partial tails
  are complete. `LLM.generate_detailed` with the launch census on shows the
  kernel serving every multi-row dense projection of width 256 or more.
- **Row count.** The kernel has a flat launch cost of 0.1-0.65 ms that does not
  depend on row count below 16-64 rows. Summed over four per-layer shapes it is
  0.59-0.98× the previous dispatch at 2-8 rows (up to about 20 ms over 42
  layers) and 1.6-3.9× faster from 15 rows. The dispatch therefore selects it
  from nine rows
  ([sweep](../../benchmarks/results/2026-11-25-gfx1151-hy4-iu8-row-sweep.json)).
- **Sized probe.** 10 prompts × 64 teacher-forced rows (640). Top-1 agreement
  is 99.69% overall with 2 flips and 98.4% in the lowest category, so both
  top-1 floors hold. Nine prompts meet every KL limit with identical greedy
  chains. `mixed_ja_en_review` has mean KL 3.2e-2 and max 4.3e-1 with 8 rows
  above 5e-2, so the limits on the complete row set fail (mean 3.2e-3, p99
  0.128, max 0.428). FP16-operand WMMA on the same probe exceeds the KL limits
  on nine of ten prompts (mean 1.2e-4 to 1.2e-1, max 7.3).
- **Round-off floor.** One float32 ulp added to one embedded element of the
  reference reproduces the effect on `mixed_ja_en_review`: mean KL 3.4e-2 and
  max 7.3e-1, with a top-1 flip at row 35 at 64 rows, the row where iu8 also
  flips. On `code_merge_intervals` and `general_en_plan` the controls that
  change anything land on the same discrete event as iu8 (logits within
  6.4e-4 of it). Five of twenty controls are bit-identical to the reference, so
  the control-median rule in [EXECUTION-PROFILES.md](../EXECUTION-PROFILES.md)
  §6.1 cannot be applied as written to a one-ulp control on this model.
- **Mechanism.** Expert selection changes where the selection margin is within
  1.31× the change in selection score. Router-score drift stays at 3e-6 to
  1e-5 for 16 to 31 layers and then jumps three to five orders of magnitude.
  On these prompts KL measures hair-trigger selections rather than arithmetic
  error; on `general_ja_explain` iu8's KL is 32× below the median control.

### 8.2 Prefill budget

Per 512-token prefill, the measured 9.39 s (54.5 tok/s) divides into routed
experts 5.73 s, dense Q8 1.27 s, per-head Q8 1.30 s, attention score and value
products 0.66 s, router 0.06 s, other kernels 0.22 s and non-kernel time
0.15 s. The attention and router products are FP32 rocBLAS GEMMs running at
about 1-2 TFLOP/s.

| Scenario | Time | tok/s | Against llama.cpp (2.07 s) |
| --- | ---: | ---: | ---: |
| Now | 9.39 s | 54.5 | 0.22× |
| Screened int8 expert kernel at its kernel-only rate, no packing cost | 5.94 s | 86 | 0.35× |
| Experts alone at 7.0 TFLOP/s | 4.34 s | 118 | 0.48× |
| Every family at 7.0 TFLOP/s | 2.00 s | 256 | 1.03× |
| Every family at 14 TFLOP/s | 1.18 s | 434 | 1.75× |

Only the first row is measured. 7.0 TFLOP/s is what the dense FP16 WMMA kernel
measures on the fourteen dense shapes. Reaching llama.cpp takes all four
families at that efficiency; the expert family alone at that efficiency leaves
prefill 2.1× slower. The expert family's floor is 0.45 s if weight-bound (107
GB of Q4_K at the measured 240 GB/s) and 0.68 s if compute-bound at 7 TFLOP/s.

### 8.3 Sustained clock and the matrix-core ceiling

Package power is capped at 45 W and the clock depends on the workload. Sampled
through the 2026-11-26 runs, the GPU held a median 1220 MHz during
hipEngine's prefill and 1710 MHz during llama.cpp's; a register-only WMMA load
sustains about 2100 MHz. hipEngine's scalar kernels draw more power per clock,
so the cap holds their clock down. The `performance` platform profile changed
neither the cap nor the result.

At steady state f16, bf16 and iu8 WMMA all issue at 20-22 T MAC/s, 256 MACs per
CU per clock, about 40 TFLOP/s for FP16 operands. Int8 is not faster per
instruction, so the three-plane int8 scheme, the only one of the three that
meets the KL limits on ordinary prompts, has a ceiling of about 14.7 useful
TFLOP/s. The dense FP16 WMMA kernel's 7.0 TFLOP/s is 17% of the FP16 ceiling.
[Evidence](../../benchmarks/results/2026-11-26-gfx1151-hy4-performance-profile-baseline.json).

Prefill is 22.4 GFLOP per token. Against the FP16 ceiling at steady state,
llama.cpp's 247 tok/s is 14% and ours 3%.

### 8.4 Grouped expert prefill (2026-11-26)

Prefill chunks of 32 or more rows now run the routed experts through a grouped
int8 WMMA kernel, `hipengine/kernels/hip_gfx1151/hy4_expert_i8.{hip,py}`:
tiles of 16 rows of one expert, Q4_K nibbles as the exact int8 weights,
activations split into three int8 planes. Per layer-chunk it takes 30-32 ms
against 71.8 ms on the pair-rows path. On whole prompts the new path takes
1.03x the old time at 32 tokens, 1.23x at 64, 1.47x at 128 and 1.68x at 256
and 512. On the public route, 3 repeats x 4 prompts, prefill is
88.35-91.34 tok/s and the request wall 7.95-8.13 s, with output ids identical
to the pair-rows build: 2.73x behind llama.cpp in prefill and 1.60x slower on
the request wall.

On the 640-row teacher-forced probe the path gives top-1 99.84% with one flip;
nine of ten prompts meet every limit, and `mixed_ja_en_review` fails mean and
max as it does for every non-bit-identical arithmetic
([evidence](../../benchmarks/results/2026-11-26-gfx1151-hy4-grouped-expert-prefill.json)).

After the change a 512-token prefill takes about 5.6 s, of which the expert
family is about 2.5 s (82 layer-chunks at 30-32 ms). The other families are as
in section 8.2, and every family at 7.0 TFLOP/s remains the condition for
parity with llama.cpp.

### 8.5 Grouped per-head projections (2026-11-26)

The per-head key and value projections of prefill chunks of 32 or more rows
run through the same grouped kernel with expert = head and raw Q8_0 weights.
On whole prompts the path takes 1.11x the scalar time at 32 tokens and
1.12-1.20x from 48 to 512, with the final top-1 identical at every length
measured. On the public route, 3 repeats x 4 prompts, prefill is
105.38-110.10 tok/s and the request wall 6.99-7.20 s, with output ids
identical to the morning build: 2.28x behind llama.cpp in prefill and 1.41x
slower on the request wall, 1.25x ahead in decode.

On the 640-row teacher-forced probe the path gives top-1 99.69% with two
flips, both on `mixed_ja_en_review`; nine of ten prompts keep the greedy chain
and meet every limit
([evidence](../../benchmarks/results/2026-11-26-gfx1151-hy4-grouped-head-prefill.json)).

A 512-token prefill now takes about 4.7 s. The two grouped families are
bound by per-block scalar work and load latency rather than the WMMA unit;
the dense Q8_0 projections (about 1.3 s) and the FP32 rocBLAS attention
products (about 0.66 s) are the remaining families of section 8.2.
