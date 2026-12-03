---
status: current
owns: Same-host Hy4 prefill measurements, limits of the kernel comparisons, and priorities for closing the gap to llama.cpp.
---
# Why Hy4 prefill is still behind

**On `hy4-flash`, 512-token prefill reached 70.15% and 70.12% of pinned llama.cpp throughput.** In two further paired comparisons on `zbook` (Radeon 8060S, gfx1151), selecting a faster rocBLAS implementation of the full FP32 attention value product raised prefill from 161.88 to 170.31 tok/s. Pinned llama.cpp ran at 242.88 tok/s in the candidate visits, leaving **0.90 s per prompt** to save at those rates. Decode stayed ahead at 13.58 vs 10.86 tok/s.

| Public p512 comparison on the same Nace Q4_K_M shards | hipEngine prefill | llama.cpp prefill | hipEngine / llama.cpp |
| --- | ---: | ---: | ---: |
| [Nov 28: staged dense Q8; baseline used in the external review](../../benchmarks/results/2026-11-28-gfx1151-hy4-staged-dense.json) | 120.16–122.58 tok/s | 243.78–248.51 tok/s | 0.4939, 0.4935 |
| [Nov 29: routed Q4_K superblocks](../../benchmarks/results/2026-11-29-gfx1151-hy4-expert-superblock.json) | 136.49–138.90 tok/s | 243.66–249.23 tok/s | 0.5583, 0.5588 |
| [Nov 29: skip future scores; keep the full value product](../../benchmarks/results/2026-11-29-gfx1151-hy4-causal-scores.json) | 144.07–146.85 tok/s | 243.31–248.95 tok/s | 0.5898, 0.5922 |
| [Nov 29: cache packed dense Q8 weights](../../benchmarks/results/2026-11-29-gfx1151-hy4-dense-q8-panels.json) | 147.28–151.05 tok/s | 241.78–248.30 tok/s | 0.6122, 0.6109 |
| [Nov 29: also pack per-head key and value weights](../../benchmarks/results/2026-11-29-gfx1151-hy4-head-q8-panels.json) | 148.67–152.28 tok/s | 241.47–247.85 tok/s | 0.6163, 0.6147 |
| [Nov 29: skip padded expert rows](../../benchmarks/results/2026-11-29-gfx1151-hy4-short-expert-tiles.json) | 156.00–158.99 tok/s | 240.06–247.82 tok/s | 0.6414, 0.6464 |
| [Nov 30: split long dense Q8 reductions](../../benchmarks/results/2026-11-30-gfx1151-hy4-dense-q8-slices.json) | 156.60–160.38 tok/s | 241.59–246.94 tok/s | 0.6514, 0.6469 |
| [Nov 30: share activation scales in three attention projection shapes](../../benchmarks/results/2026-11-30-gfx1151-hy4-q8-shared-scale.json) | 157.62–161.85 tok/s | 238.58–245.36 tok/s | 0.6581, 0.6558 |
| [Nov 30: fuse routed expert gate, up and activation](../../benchmarks/results/2026-11-30-gfx1151-hy4-fused-expert-gate-up.json) | 160.22–163.42 tok/s | 239.37–247.62 tok/s | 0.6649, 0.6656 |
| [Nov 30: select the full FP32 value product](../../benchmarks/results/2026-11-30-gfx1151-hy4-selected-value-gemm.json) | 169.29–172.49 tok/s | 239.98–247.07 tok/s | 0.7015, 0.7012 |

Each row covers two runs in the `performance` profile: one request at a time, four pretokenized prompts, three repeats, 512 input tokens, 33 greedy outputs and context 1024. Ranges span per-prompt medians; each ratio is a run's geometric mean of paired medians. All 24 continuations matched within each comparison. The artifacts include the commands, comparator identity and numerical checks; matching token IDs alone is not the production accuracy test.

[Section 6](#6-ranked-next-experiments) gives the priorities after the external review. Sections 1, 3 and 4 describe the [November 24 measurement](../../benchmarks/results/2026-11-24-gfx1151-hy4-gap-analysis.json) at `0274eb7da`, **not** the speed or kernel mix of the current branch. [Section 8](#8-dense-default-audit-and-prefill-budget-2026-11-25) records the intervening dense, expert and per-head changes.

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

The table reports upstream results from pinned source snapshots. All three ran on Strix Halo machines, but not our physical host.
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
- [Kapitsa's Hy4 fast profile](https://github.com/nace-ai/kapitsa/blob/4f3ec6b9c05d00535a3a7752436734af8fc322e2/docs/usage.md#L1416) reports about 60% higher prefill throughput with 64-row expert tiles on the M5 Max (4,096 input tokens in 2,048-row chunks). Its [attention implementation](https://github.com/nace-ai/kapitsa/blob/4f3ec6b9c05d00535a3a7752436734af8fc322e2/src/model/hy4_ops.h#L136-L166) can keep latent keys in cache and expand per-head keys and values into temporary storage for prefill. This trades shorter attention dot products for projections and scratch space; it is not evidence that hipEngine needs a permanently expanded cache. The Metal kernels, MLX weight pack and rates do not transfer to gfx1151.

## 3. Prefill: three projection families dominate

The November 24 `rocprofv3` trace covers two 256-row prompt chunks followed by warm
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

The last warm decode step in the November 24 trace has 1,337 kernel dispatches, 67.344 ms of kernel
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

- **Long requests select a different implementation.** The [generator](../../hipengine/generation/hy4_gguf.py) requests `len(prompt) + max(0, max_tokens - 1)` positions. With the required kernels present, a request that fits the [dense attention limit](../../hipengine/runtime/hy4_device.py) (2,048 positions for this model) uses `Hy4DeviceSession`; a larger request starts on `Hy4Session`. Even a prompt shorter than 2,048 can cross the limit because of its requested output. The p512 comparison does not establish long-context performance.
- **Greedy equality is a narrow result.** Earlier 512-token host/device
  diagnostics showed larger logit differences than the shorter parity test,
  despite equal greedy IDs. Reduction order was asserted as the cause without
  localization. Compare teacher-forced logits and intermediate layers before
  assigning a cause. FP16 matrix-core candidates need the applicable production
  numerical and task-quality gates, not merely this prompt's argmax.
- **The upload bug was fixed; the cause of the GPU fault remains open.** Aborts predate the device session. On November 29 a copy-engine page fault surfaced as `HIP error 700`. Delayed-copy tests reproduced early reuse of shared pinned storage. The [session now owns its upload buffer](../../worklog/entries/20261129T114352.118089Z-lhl-hy4-q4-superblock-prefill-e5e433.md) and waits before reuse or release. No failing transfer was identified, and passing reruns are not a reliability soak.
- **External numerical contracts differ.** Gufo E17 reports logit KL,
  perplexity, and top-token agreement against its references, not universal
  token identity. Its profile is evidence about its implementation, not a
  substitute for our numerical validation.

## 6. Ranked next experiments

The reviewer used the November 28 measurements and ran no GPU benchmarks. The later Q4_K trace still identifies projections and attention as the largest targets. These are **kernel durations**, not public prefill latency:

| Kernels timed per 512-token prefill | hipEngine, [Nov 28 staged trace](../../benchmarks/results/2026-11-28-gfx1151-hy4-staged-dense.json) | hipEngine, [Nov 29 superblock trace](../../benchmarks/results/2026-11-29-gfx1151-hy4-expert-superblock.json) | llama.cpp, [width-512 trace](../../benchmarks/results/2026-11-21-gfx1151-hy4-llama-phase-profile.json) |
| --- | ---: | ---: | ---: |
| Grouped quantized projections / llama.cpp `mul_mat_q` | 3,005 ms | 990–995 ms Q4 + 1,326–1,327 ms Q8 | 1,132 ms |
| Activation preparation for those kernels | 130 ms | 36 ms Q4 + 88 ms Q8 | 97 ms `quantize_mmq_q8_1` |
| hipEngine FP32 matrix products **including the router** / llama.cpp fused causal attention | 968 ms | 933–935 ms | 308 ms `flash_attn_tile` |

The tables in the artifacts cover different prompts and group operations differently: hipEngine times softmax separately, while the llama.cpp flash tile includes it. The November 28 artifact lists the twelve largest symbols; their sum, 4.33 s, is not a complete kernel total. llama.cpp's 1.93 s is the sum across all its prefill kernels. Subtracting the columns identifies where to look, not exactly how much time an implementation will save.

1. **Localize the next fault without losing the first error.** Keep the upload ownership tests. If a run faults, save the first failing HIP call, preceding copy ranges and stream/session lifetimes, then replay the same input on the unchanged build. Six of the old loop's 25 decisions were recorded as crashes; these are iteration counts, not a request failure rate. Two of the cited runs (12 and 13) failed with an empty tracked diff; iteration 21 had a candidate patch. Don't count a partial run as a throughput result or assume that the last kernel launched caused the fault.
2. **Keep the causal score change; leave the Q8 scale layout unchanged.** The flattened FP32 causal attention patch cut the 64-head operator from 22.0 to 10.7 ms and reached a public ratio of 0.5347 once versus 0.4937. On 640 p512 teacher-forced rows, ordinary prompts met the KL limits; the independent timing run faulted. The block-major activation scale/sum patch reached 0.5022 once (+1.7%) on the older build. After the upload fix, the [rebased Q8 layout](../../benchmarks/results/2026-11-29-gfx1151-hy4-q8-layout-screen.json) matched all 1,248 full-vocabulary rows and all 18 complete answers. In the [four-pair confirmation](../../benchmarks/results/2026-11-29-gfx1151-hy4-q8-layout-confirmation.json), hipEngine prefill was 0.71% faster candidate-first but 0.33% slower parent-first. The gain did not reproduce in both orders; the patch did not ship. The [score-only result](../../benchmarks/results/2026-11-29-gfx1151-hy4-causal-scores.json) served as the control for the packed-weight comparison: it preserved all 1,248 full-vocabulary logit rows bit for bit and all 18 complete task answers against the superblock build. The older flattened patch also shortens the value reduction, so its original gain is **not** an additional gain against this control. [Run records and patch identities](../../worklog/entries/20261129T124504.800040Z-lhl-hy4-prefill-review-a9d516.md).
3. **Use causal matrix-core attention to reduce both score and value work.** In [Gufo E7](https://github.com/franzmoca/hy4-gufo-extension/blob/dbd4aad137d0da4af793937f563ef487320f5fea/docs/EXPERIMENTS.md#e7-fused-matrix-core-prefill-attention-2026-11-19), binary16 tiles with FP32 online softmax raised throughput 23% on a 3,712-token prompt. On this host, [FP16 operands for both products](../../benchmarks/results/2026-11-29-gfx1151-hy4-fp16-attention-screen.json) reduced p512 operator time from 7.51 to 4.79 ms for 32 heads and from 15.38 to 9.17 ms for 64 heads, including casts and sink softmax. All 640 teacher-forced top tokens matched, but four ordinary prompts exceeded the production divergence limits. This was a pair of rocBLAS products, not a fused kernel or a public throughput result. [Omitting only the masked terms in the FP32 value product](../../benchmarks/results/2026-11-29-gfx1151-hy4-causal-values-screen.json) reached 62.02% and 61.33% of llama.cpp prefill throughput. All 1,248 teacher-forced top tokens matched the parent, but one of 18 complete task answers introduced an incorrect break-even formula for speculative decoding. The change did not ship. [Selecting a faster full FP32 value product](../../benchmarks/results/2026-11-30-gfx1151-hy4-selected-value-gemm.json) cut the traced time for all 42 value products from 361–372 ms to 149–153 ms without dropping masked terms. Thirteen of 18 complete answers matched exactly; a blind paired review found no loss of a required criterion in the other five. [Selecting faster FP32 **score** products](../../benchmarks/results/2026-11-30-gfx1151-hy4-score-solution-screen.json) also roughly halved their traced time, but introduced a factual error about native INT4 hardware on a held-out quantization question. It did not ship, despite passing the fixed-history numerical checks. The review's 0.15–0.35 s for attention is a hypothesis for this host. A fused kernel **replaces** the causal FP32 work in item 2; the two projected savings cannot be added.
4. **Reduce work per product in grouped Q8; measure stalls before another tile sweep.** Applying Q4_K scales once per superblock already cut routed projection time from 1.52–1.56 s to 0.99 s. That does not carry over automatically to Q8_0, which has a scale per 32 weights: the [two-component FP16 screen](../../benchmarks/results/2026-11-29-gfx1151-hy4-flash-branch-screen.json) took 30–33% longer on the two widest matrices, preparation included. Gufo E17's single-pass FP16 arithmetic helped routed experts (2.57 → 1.36 s), but its grouped value projection was a tie. Record matrix issue, wait reasons available on gfx1151, clocks and real route occupancy alongside time. Aggregate wave-wait counters exist for the older grouped kernel, not a diagnosis of scale broadcasts or accumulator dependencies. The [short-tile trace](../../benchmarks/results/2026-11-29-gfx1151-hy4-short-expert-tiles.json) counted 9,529 of 29,462 expert tiles with one to eight live rows across all 41 routed layers on one p512 prompt. Skipping their upper eight rows cut expert projection time from 1,006–1,093 ms to 822 ms for the same 123 dispatches. Packed dense Q8 projections alone still took 1,113–1,124 ms. [Replacing them with three FP16 rocBLAS products](../../worklog/entries/20261129T232308.869095Z-lhl-hy4-dense-residual-42b333.md) took 4.47–6.40 times as long on four weight shapes, even with inputs converted before timing. The corrections reduced rounding error but did not recover speed. In an [isolated profile of the packed Q8 kernel](../../worklog/entries/20261129T233707.744306Z-lhl-hy4-packed-q8-profile-91bced.md), the gate and output projections had the same number of weights and matrix operations, but fetched 829 and 1,583 MiB respectively. The counters do not distinguish activation reads from weight reads or attribute stalls to particular instructions. [Splitting the reduction](../../benchmarks/results/2026-11-30-gfx1151-hy4-dense-q8-slices.json) reduced the wide attention output's fetches by 58.8% but increased the gate's. Using slices only on long, narrow-output matrices raised public prefill throughput in both run orders. A paired trace confirmed which projections ran, but did not show a consistent time reduction for those projections alone. Fewer memory reads do not explain the whole result.
5. **Measure the long-request route separately.** Use requested capacities just below, at and above 2,048, plus an unrelated longer prompt. Record session type, output quality, expert occupancy, peak memory and public prefill rate for each. Port sparse selection and attention to the device before attributing long-context speed to a wider device chunk. On Gufo's 3,712-token case, [512 → 2,048 rows per pass](https://github.com/franzmoca/hy4-gufo-extension/blob/dbd4aad137d0da4af793937f563ef487320f5fea/docs/EXPERIMENTS.md#e8-wider-prefill-passes-snapshots-of-live-ring-rows-2026-11-19) gave 294 → 360 tok/s; [2,048 → 4,096](https://github.com/franzmoca/hy4-gufo-extension/blob/dbd4aad137d0da4af793937f563ef487320f5fea/docs/EXPERIMENTS.md#e37-4096-token-prefill-passes-2026-11-20) gave another 7.4% on a later build. Neither result predicts a p512 gain here.

[Reusing Q8 input preparation](../../benchmarks/results/2026-11-30-gfx1151-hy4-dense-stage-reuse-screen.json) removed 54 launches but did not improve public prefill: 168.18 and 170.39 tok/s versus 170.96 on the unchanged build. Those launches accounted for less than 0.1% of kernel time in both baseline traces. Target the matrix products rather than further reductions in preparation calls. For routed Q4_K down projections, [dropping the low FP16 activation component](../../benchmarks/results/2026-11-30-gfx1151-hy4-expert-down-component-screen.json) saved 20.6–24.5% of isolated kernel time but failed the production divergence limits on nine ordinary prompt histories. [Transposing the weights while retaining both components](../../benchmarks/results/2026-11-30-gfx1151-hy4-expert-down-panel-screen.json) preserved every tested logit and reduced isolated projection time by 13.2–20.6%. In public generation, packed copies for 21 of 41 layers cost 13.29 GiB. Prefill reached 69.42% and 69.83% of llama.cpp against a fresh control of 69.66%. Keep the raw weights: the isolated gain did not translate into a reproducible improvement against llama.cpp.

[Fusing the Q8 gate and up products with their activation](../../benchmarks/results/2026-11-30-gfx1151-hy4-q8-gate-up-screen.json) also left public prefill unimproved. The dense layer took longer in both operator runs. Across all 41 shared experts, pairing the original and fused implementations on the same warmed model gave 171.14 vs 170.74 tok/s in one order and 169.84 vs 169.77 in the other. The fused outputs matched the accepted logits bit for bit; removing the intermediate writes was not enough to justify changing the runtime.

[Building the expert plan on the GPU](../../benchmarks/results/2026-11-30-gfx1151-hy4-device-plan-screen.json) removed 41 route-ID readbacks and 246 plan uploads per prompt (8.21–8.42 MiB), but neither matched run improved prefill: 170.79 and 170.94 tok/s versus 171.27 with CPU planning. The GPU version launched against 992 tiles per layer rather than the 648–766 used on these prompts. The comparison did not isolate padding cost. A [second GPU planner](../../benchmarks/results/2026-11-30-gfx1151-hy4-live-plan.json) launched exactly the same live tiles as the CPU planner and read back only 164 bytes per prompt. All 1,248 tested logit rows matched bit for bit. Prefill reached 171.43 and 170.82 tok/s versus 171.36 for CPU planning. Reducing transfers did not yield a repeatable end-to-end gain; keep the CPU planner.

With that same plan, [sharing raw Q4_K weights across adjacent down-projection tiles](../../benchmarks/results/2026-11-30-gfx1151-hy4-paired-down.json) improved public prefill from 171.12 to 172.06 and 172.44 tok/s. It requires no packed weight copy. Both runs still trailed llama.cpp (244.74 and 244.89 tok/s). All 18 completed answers matched the previous build. [Applying the same weight reuse to the fused gate/up projection](../../benchmarks/results/2026-12-03-gfx1151-hy4-paired-gate-up-screen.json) preserved every tested output but took 0.3–8.7% longer on three captured layers across both timing orders. Keep tile pairing in the down projection only; the gate/up candidate did not advance to public timing.

[Preparing each routed gate/up input once per token](../../benchmarks/results/2026-11-30-gfx1151-hy4-token-stage-screen.json) reduced the staged data from 70–72 MiB to 3.1 MiB per tested layer. Nevertheless, preparation plus projection took 1.9–3.8% longer on all three captured layers in both timing orders. The full-model logits matched bit for bit. Keep the per-route layout; no end-to-end candidate throughput was measured.

[Using two activation planes only in the dense attention gate](../../benchmarks/results/2026-11-30-gfx1151-hy4-attention-gate-planes.json) cut preparation plus projection time by 22.3–30.5% on captured 32- and 64-head inputs. All 1,248 top-token predictions still matched, but six prompt histories exceeded the ordinary divergence limits. The held-out rate-limiter case reached a maximum KL of 0.423 against the 0.05 limit. Keep three planes; matching greedy outputs did not establish equivalent output probabilities. [Expanding the same gate weights to FP32](../../benchmarks/results/2026-11-30-gfx1151-hy4-attention-gate-fp32.json) did not recover speed: the faster of two layouts took 2.40–2.63 times as long as the packed Q8 path on both captured widths, even with expansion and upload excluded.

[Writing queries in head-major order](../../benchmarks/results/2026-11-30-gfx1151-hy4-query-layout.json) preserved every tested FP32 score but did not consistently reduce query construction plus scoring time at 512 tokens for either head count. The shipping query layout stays token-major.

[Projecting keys instead of queries](../../benchmarks/results/2026-11-30-gfx1151-hy4-key-side.json) reduced projection plus scoring time by 27.9–29.8% on two captured layers. It preserved all 1,248 top-token predictions, but three ordinary prompts exceeded the maximum allowed KL divergence of 0.05. The worst reached 0.3123 on the held-out rate-limiter prompt. Keep the query projection; the key-side variant did not advance to end-to-end timing.

[Fusing the attention output gate with preparation for its Q8 projection](../../benchmarks/results/2026-11-30-gfx1151-hy4-gate-stage.json) preserved every packed byte, scale and output on the two captured layers. Preparation plus projection took 0.8–3.6% longer at the tested widths and timing orders. Keep the separate kernels.

[Assigning an output column to each lane](../../benchmarks/results/2026-11-30-gfx1151-hy4-column-lanes.json) reduced gate, preparation and projection time by 2.14–2.58% on the captured 64-head layer. Using it in all 30 such layers changed public prefill by only +0.005% and +0.083% in the two run orders. The candidate won 17 of 32 adjacent request pairs, with every continuation unchanged. Keep the shipping projection; the paired timings do not establish an end-to-end gain.

**Keep the same production accuracy bar.** Top-16-of-512 routing can amplify a small change in the order of sums. The older 64-head-only attention variant reached 0.5302 and 0.5291 and matched all 24 greedy continuations, yet `code_merge_intervals` row 30 kept its top token while the margin fell from 9.72 to 0.063. Ordinary-prompt KL exceeded both the mean and max limits. That prompt is **not** an exception. Check ordinary mean/p95/p99/max KL (0.001/0.005/0.02/0.05), overall and per-category top-1, held-outs, tails, repeatability and task quality under the [production profile](../EXECUTION-PROFILES.md). Only the [documented mixed-language case](../testing/2026-11-26-hy4-hair-trigger-prompts.md) has advisory KL; it still counts toward top-1. Gufo's approximately 0.084 KL against llama.cpp and Kapitsa's 0.203–0.232 across its own arithmetic paths use different references. Neither justifies changing these thresholds.

The review's 165–175 tok/s estimate is a projection, not a measured ceiling. The completion test remains two independent, matched public p512 runs **above 1.00×** pinned llama.cpp, with production accuracy and decode preserved.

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

**November 24 decision:** pursue a matrix-core prefill execution path across experts,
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
| Nov 25 measurement | 9.39 s | 54.5 | 0.22× |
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

At that revision, 512-token prefill took about 4.7 s. Scalar work and load latency were suspected limits of the grouped kernels; the [captured-route experiments](../../worklog/entries/20261126T182533.545828Z-lhl-hy4-grouped-kernel-stalls-6f7a9f.md) did not isolate a stall reason. The newer measurements and remaining budget are in [section 6](#6-ranked-next-experiments).
