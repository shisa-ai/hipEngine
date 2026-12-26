---
status: current
owns: Post-refactor optimization campaign: which model-specific speedups to test elsewhere on gfx1151 and gfx1100, and how to tell whether they transfer.
---
# Post-refactor optimization

Start with a trace of Qwen4 on both GPUs and NemoChonk Flash on Strix Halo.
Look for time spent converting intermediates, rereading expert weights and
splitting large projections at small cache boundaries. These are the first
questions to ask, not a commitment to port the Hy4 kernels. If the trace shows
a larger gap elsewhere, follow it. Share an implementation only after checking
that the consumers need the same layout, precision and lifetime.

Review baseline: `7aa002317`, 2026-12-27. This is a proposed campaign, not a
new benchmark run. Historical measurements below describe the named routes;
none predicts another model's speedup.

## What changed in Hy4.1 Flash

On Radeon 8060S (gfx1151), the INT4 safetensors model went from **427 to 939
tokens/s** at 4,096 prompt tokens (2.20×), reaching 888 at 16,384. See the
[bench_prefill_lengths.py results and validation](../../worklog/entries/20261226T144049.465386Z-lhl-hy41-prefill-df63cf.md)
and [model card](../model-cards/MODEL-HY4.1-FLASH.md). The older GGUF route is
not the comparison. The 1,000 tokens/s target remained open.

These are development checkpoints from the commit messages (`git show -s <id>`),
not independent ablations. Read down a column only with the chunk size and
input conditions in mind. A dash means no figure quoted here.

| Commit | Change and conditions | 4,096-token prompt | 16,384-token prompt |
| --- | --- | ---: | ---: |
| `46f6b3669` | 2,048-row chunks, one-pass window attention, Q8_0 conversion in local memory; before attention operand prefetch | 585.5 (408 in this comparison) | — |
| `5720af7f8` | Packed attention handoffs, same 2,048-row chunks | 599.7 → 715.5 | — |
| `6a96596b6` | Expert column ordering and router input reuse | 736.0 at 2,048 rows; 767.1 at 4,096 | — |
| `6fec0f04d` | One pass over selected histories, 4,096-row chunks from here on | 838.2 | 745.4 |
| `76cd51c13` | Register loads, paired code conversion, two key tiles per query load | 900.8 | 797.3 |
| `ab9438454` | FP16 pooled scores and radix cutoff | — | 856.2 |
| `63f93a3b1` | Read Engram ahead and overlap expert planning; unseen / repeated text | 877 / 924 | 880 / 889 |
| `2a8f93cb9` | Packed routed experts; unseen / repeated text | 913 / 967 | 910 / 924 |

Columns give throughput in tokens/s at the indicated prompt length. Repeated
text can warm backing storage even when the engine processes the entire prompt.
Do not substitute the best repeated run for the final length benchmark.

The server check matters separately: a 193,297-token prompt took 256 s instead
of 690 s. The follow-up reused 193,024 tokens and took 1.5 s to first token.
Both retrieved a code word. The remaining costs included gate/up projections
and a short tail that ran alone (about 0.2 s for ten tokens). Test ragged ends,
not just aligned lengths.

## Transfer hypotheses and first tests

### 1. Have the producer write what the next kernel reads

Trace projection → rotary → attention → output projection and router → gather
→ gate/up → activation → down → weighted reduction. At each edge record shape,
stride, type, bytes written and reread, temporary allocation, launches and waits.
A fast matrix multiply can still leave a costly FP32 write followed by an FP16
repack. Try one direct packed handoff at a time, keeping FP32 accumulation
where required. Check the whole chain, including any second consumer that now
needs a conversion.

Hy4 removed a query copy and separate gate work and passed packed queries,
values, gates and outputs through [attention](../../hipengine/kernels/hip_gfx1151/attention/hy4_fused.hip).
The 599.7 → 715.5 step was 19.3% higher throughput, not a precision-only test.
[Expert gate/up](../../hipengine/kernels/hip_gfx1151/int4_g128_expert.hip) later
wrote the down projection's input directly; one kernel combined the FP16 route
outputs. Distinguish eliminating an existing round trip from introducing a new
rounding point, especially before routing or top-k selection.

### 2. Reuse expert weights across row groups

Compare visiting all columns for one row tile before the next tile with visiting
all row groups of one expert for the same 32 columns first. The latter gives
nearby workgroups a chance to hit cache; it does not guarantee one physical
read. Keep the route list, arithmetic and tile shapes fixed. Measure weight
traffic, time and the distribution of tiles per expert, including odd starts,
empty experts and uneven tails. If almost every expert fits one tile, move on.

For `T` tokens, `k` routes and `E` experts the mean is `T × k / E`. The mean
says nothing about skew. Capture actual histograms before choosing a tile.

| Rows in chunk | Qwen4, 8 of 256 | NemoChonk Flash, 10 of 512 |
| ---: | ---: | ---: |
| 4,096 | 128 | 80 |
| 8,192 | 256 | 160 |
| 16,384 | 512 | 320 |

Inspect [routed_panel_kernel](../../hipengine/kernels/hip_gfx1151/ternary_g128.hip#L583):
`blockIdx.x` selects the column and `blockIdx.y` the tile. Preserve its adaptive
row widths in the first comparison. In the [Hy4 synthetic test](../../benchmarks/experiments/2026-12-26-hy41-expert-load-ahead-Xexz6EGcXFmo.md),
loading weights early made gate/up slower (12.2 → 15.3 ms); grouping columns
brought down projection from 6.81 to 5.51 ms. Test locality before adding prefetch.

### 3. Size batches independently of state checkpoints

Hy4 runs feed-forward projections and experts on 4,096 rows while attention advances in
512-token pieces and saves sliding windows as it goes. Trace the actual rows
at each stage, not just the configured maximum. Compare larger outer batches
at fixed attention, recurrence and prefix snapshot boundaries. Then vary the
inner size separately. Track peak scratch, first-token latency, context capacity,
reused tokens and tail cost. Keep causal order and the existing state owner;
check resume before, at and after each boundary, including eviction and wrap.
A larger batch loses if it buys throughput by breaking the required context.

### 4. Move fewer operands into the matrix instructions

[Hy4 dense FP16](../../hipengine/kernels/hip_gfx1151/hy4_dense_fp16.hip) reads
activations into registers and places pairs of codes into FP16 mantissas with
a byte permute. Test bit-exact Q8_0 conversion first, then group-128 INT4.
AWQ/PARO need their own layouts; Q4_K needs block scales, Q5_K/Q6_K also need
high bits. IQ4_NL lookup and ternary expansion need different decoders. Compare
against the native decoder on extreme codes, scales, tails and both matrix
orientations. Inspect register spills and local-memory traffic. [Larger tiles](../../benchmarks/experiments/2026-12-26-hy41-dense-fp16-variants-6QoFuDQ3WVrp.md)
helped one orientation and hurt the other. Do not generalize one tile size.

### 5. Fuse the expensive part of sparse attention

Hy4 packs history once per piece in groups of four. One workgroup keeps 32
heads' queries while streaming scores, running softmax including the sink, and
values over 2,048 selected positions. Four counting passes find the 511th
threshold without a full sort. Exact selection from given scores does not make
FP16 score generation exact. Check ties, order, masks and selected sets separately.

[NemoChonk Flash](../../hipengine/kernels/hip_gfx1151/nemochonk_index.hip#L337)
and [Qwen4 sparse attention](../../hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip#L1948)
already have radix selection. [Qwen flash prefill](../KERNELS.md) already uses
online softmax. Count materialized scores, indices, history gathers and repeated
query loads first. Compare at long context and short tails. Keep the live-span
attention interface and an unfused fallback.

### 6. Hide only work that can safely overlap

Hy4 chunks previously waited 77–720 ms for Engram rows (`63f93a3b1`). Reading
the next chunk while computing the current one is storage-specific. The more
general experiment is to run the independent shared expert while the host plans
routed work. Look for an exposed wait before adding concurrency to Qwen or
Gemma's parallel branch. Compare total time under contention, not just overlap
in a trace. Test wrong and unused predictions (`86c360581`), cancellation,
failed reads and buffer reuse. Never publish incomplete state.

## Where to start after the refactor

These priorities order investigation, not expected gains. Confirm what the
production plan actually selected before attributing old costs to the new path.

| Priority | Candidate | First question |
| --- | --- | --- |
| First | [Qwen4-35B-A3B](../model-cards/MODEL-QWEN4-35B-A3B.md) | With routed F16, F16 router, wide Q8 and row-split recurrence already present, are expert rereads, conversion or chunk splits still visible? General dense F16 missed the mixed Japanese/English quality limit. |
| First | [NemoChonk Flash](../model-cards/MODEL-NEMOCHONK-FLASH.md) | Do multi-tile experts benefit from column ordering? Where do packed intermediates or sparse histories expand? |
| First | [Gemma 4 MoE](../model-cards/MODEL-GEMMA4.md) | Can the parallel dense branch cover planning? Preserve GELU, expert scales and separate normalization. |
| Next | [Qwen3.8-27B](../model-cards/MODEL-QWEN3.8-27B.md) | Which dense matrix loads and repacks remain around the fused gate/up path? |
| Next | Qwen3.5 MoE / PARO | Compare the [existing compact and fused paths](../KERNELS.md) before changing expert order or sharing rotated activations. |
| Next | Gemma 4 dense and Laguna | Do sliding layers reread queries across key tiles? Check whether projections already fill the GPU before widening them. |
| Later | [NemoChonk Nano](../model-cards/MODEL-NEMOCHONK.md) | Audit BF16 trunk and MXFP4 expert handoffs. This is not Flash's ternary route. |
| Later | OCR and vision encoders | Profile dense projections and attention at real image shapes; do not assume causal text masks. |

## gfx1151 versus gfx1100

Use the [hardware ceilings](../OPTIMIZATION.md) to frame separate bets. Both
use wave32. Peak bandwidth is not sustained throughput. W7900 figures do not
describe every gfx1100 board. The Hy4 results above are **gfx1151 only**.

| Decision | gfx1151: 8060S, Strix Halo | gfx1100: Radeon Pro W7900 |
| --- | --- | --- |
| Reference ceiling | 40 compute units, 59.4 TFLOP/s FP16 matrix peak, 256 GB/s peak | 96 compute units, 123 TFLOP/s FP16 matrix peak, 864 GB/s peak |
| Weight locality | 2 MiB L2, 32 MiB MALL; rotate weights and check full-model traffic | 6 MiB L2, 96 MiB Infinity Cache; retest reuse distance beyond cache and count idle workgroups on narrow shapes |
| Batch size | Measure shared-memory bandwidth contention from CPU readers and GPU work together | Budget resident weights, KV and scratch in device memory first; separate host transfers from device reads |
| Kernel shape | Compare bytes saved with spills and lost occupancy on large tiles | Retune row/column split and workgroup count to fill more compute units; check short verification batches separately |
| Starting route | Trace Qwen4 and Flash; use Hy4 as the worked example | Trace the same supported Qwen4 quant and shape first; check narrow partitioned attention versus large-row WMMA rather than assuming identical dispatch |

Run baseline versus candidate **within each board**. Match checkpoint, quant,
profile, context, prompt IDs, batch and cache policy across boards where feasible.
If a model does not fit or a format lacks an implementation, record that constraint;
a shape replay is not an end-to-end port. Share correctness fixtures and layout
contracts; tune dispatch by supported geometry and resources, never model identity.

## Second pass: what other models change about the plan

**Check dispatch and real shapes before writing a kernel.** Add a resumed
Qwen3.8 request to the first traces. Capture the rows each call actually sees,
how much history it attends to, and the distribution of work within those rows.
The following examples are gfx1151 results unless marked W7900.

### A faster existing route can beat a new kernel

On Qwen3.8-27B Q4_K_M, [removing a projection override](../../benchmarks/experiments/2026-12-22-source-f16-prefill-removal-tH2uwYlh0h69.md)
let the registered T16 kernel handle the state-space output. Served prefill
with log probabilities at 2,020 tokens fell from 20,259 to 7,516 ms. Plain
requests already used 256-row chunks and never hit the slow route. This was
one run per case, useful for finding a dispatch problem, not a speed guarantee.
Compare plain, sampled, log-probability and constrained requests with the same
prompt. Trace each selected implementation before changing the shared kernel.

The [resumed prefill experiment](../../benchmarks/experiments/2026-12-23-prefill-short-chunk-attention-Oie49o0unDoO.md)
on the same model changed attention eligibility from new rows to attended
length. With 5,500 held tokens and 128 new ones, native versus AOTriton was
5,052 versus 408 ms including the output head (best of two or three). The
packed path already handled this case. Compare equal new lengths at different
prefixes and equal total lengths at different splits. For windowed or sparse
attention, count visible keys too. Do not transplant the 512-token cutoff to
Qwen4: mask storage and query parallelism have their own constraints.

### A batch can be too small, too large or badly split

- [Gemma 4](../../worklog/entries/20261219T225240.494998Z-lhl-gemma4-gfx1151-prefill-165eea.md):
  raising the eligible text block to 2,048 changed 2,048+1 from 1,067.44 to
  1,009.78 ms, but 1,191+1 from 888.92 to 587.08 ms by avoiding a short
  second call. Estimated non-weight memory at 4,096 context rose from 1.533
  to 2.775 GiB. Check the memory estimate before loading and actual use after.
- [Qwen3.8](../../benchmarks/experiments/2026-12-22-whole-prompt-row-cap-i5b5RVbvw7h3.md):
  after the dispatch fix, **capping** the dense call at 1,024 rows took the
  2,020-token case from 7,516 to 6,419 ms. An earlier cut hurt Qwen3.6 MoE.
  These were one or two runs per case, not W7900 evidence. Compare uncut,
  capped and balanced final calls before changing a shared batch policy.
- NemoChonk Flash (`6141da776`): wider prompt calls and pooled KV pages took
  a 4,096-token prompt with eight slots from 419 to 596–609 tokens/s in the
  resident loop. Calls narrowed once generation began. Test an empty server
  separately from one with active decoders; measure their inter-token latency.
- NemoChonk Nano (`5567d92f2`): saving the second prompt state only near a
  boundary cut a 552-request server run with room for five states from 72 to
  55 s without slowing follow-ups. Measure checkpoint calls, bytes, evictions
  and useful hits for one-shot and branching chats. Do not copy the 32-token
  policy without checking where continuations diverge.

### Optimize the distribution, not the mean

The 80-row mean for Flash is a particularly bad synthetic fixture. In the
[split-kernel test](../../benchmarks/experiments/2026-12-24-ternary-expert-split-kernels-2hHxhpbW0lr4.md),
uniform 80-row up projections improved from 21.6 to 32.2 TFLOP/s. But 69% of
real routes landed in 97–128-row tiles. Across 36 layers of a 4,096-token
prompt, up plus down **regressed** from 1,853 to 1,919 ms. Keep the [adaptive
128-row baseline](../../benchmarks/experiments/2026-12-24-ternary-expert-tile128-IPpyCGlrj0ne.md);
[256-row tiles](../../benchmarks/experiments/2026-12-24-ternary-expert-tile256-K0rNeA99YWkw.md)
also lost. Replay actual layer routes and weight formats, including padding.
Count useful rows and issued rows separately. Even [24% repeated expert uses](../../benchmarks/experiments/2026-12-24-ternary-shared-experts-gBz39c4t6aGc.md)
at eight concurrent requests did not make shared decode jobs faster. Do not
extend a prefill grouping win to decode by default.

### Sometimes expanding weights wins

Packed handoffs save activation traffic, but [Flash dense U27_1](../../benchmarks/experiments/2026-12-24-ternary-bf16-expand-PEsaIrPXrkI9.md)
benefited from expanding weights once per launch. On random weights at
30,720 × 5,632, INT8 versus BF16 took 5.2 versus 5.8 ms at 512 rows, but
41.4 versus 30.8 ms at 4,096. Include expansion and scratch in the comparison.
Also inspect generated code: [constant store indices](../../benchmarks/experiments/2026-12-24-ternary-panel-scratch-9Q8W88e8EXgh.md)
kept accumulators in registers, reducing scratch from 272 bytes to zero and
raising synthetic throughput from 17.0 to 35.6 TFLOP/s. Check spills on each
GPU and compiler build before attributing a slowdown to memory bandwidth.

### Find the dimension that still has parallel work

[Nano prefill](../model-cards/MODEL-NEMOCHONK.md#L124) used matrix units for
dense and sparse multi-query attention. At 4,096 tokens the profiled attention
stage fell from 720.54 to 134.99 ms, but whole-request wall time only from
5,210.56 to 4,612.78 ms. Re-rank the remaining stages after a win. Reuse the
parity cases: shuffled pages, nonzero prefixes, padded selections and fully
masked rows.

Flash decode had only one query. Splitting index keys into groups of 1,024,
resolving each cache row once and vectorizing loads raised decode after 4,096
tokens from 12.40 to 15.42 tokens/s (`ac02dbee5`). Test key partitioning only
when queries leave compute units idle. Include partial-result reduction and
short-context overhead. Qwen4 on gfx1100 already partitions narrow attention.

### Account for drafts separately on gfx1100

The [W7900 Qwen4 comparison](../../worklog/entries/20261217T125006.234054Z-lhl-qwen4-w7900-5fd09d.md)
reported a ten-prompt median of 125.75 tokens/s with automatic-depth multi-token
prediction and a Q8_0 sidecar versus 73.24 autoregressively. That is a decode
comparison, not faster prefill. Fix the provider and depth when isolating a
kernel, then retest automatic mode. Record accepted tokens per step, draft and
verification time, first-token latency and output rate. Match weights and KV
format before attributing cross-engine differences to hardware. The later
[wide prefill gate](../../worklog/entries/20261217T192415.715028Z-lhl-qwen4-prefill-d72f8d.md)
ran on the 8060S; shared plan selection did not validate W7900 numerics.

## Third pass: what to test after Hy4.1 crossed 1,000 tokens/s

These are development results from `hy41-prefill` on gfx1151, not release
numbers. See `git show 6cf69cff1` for the experiment records and `git show -s`
for the later commits cited below. Start with the shapes the target model runs.

### Check how many workgroups finish together

**Qwen4 wide Q8 and Qwen3.8 dense projections.** Count row and column tiles,
resident workgroups and how many run in the last round. In one Hy4 projection,
80 of 96 workgroups could run together. Delaying code conversion alone made it
slower. Reusing registers, changing tile order and fitting the last workgroups
alongside the others helped (`fed9d9657`): `bench_prefill_lengths.py` at 4,096
tokens went from 949 to 1,009 tokens/s. Check spills and time both matrix
orientations on each GPU. More resident waves did not always help.

Two cheap tests can rule out larger changes (`6cf69cff1`):

- **Wider calls:** compare time per 512 rows at fixed useful work. Hy4's gate
  and output projections were already flat from 512 to 4,096 rows in a replay;
  gate scratch alone grew from 16 to 128 MiB. No runtime change was tested.
- **Weight expansion:** estimate how much conversion costs by timing a diagnostic
  kernel that skips it. This produces wrong answers and cannot be a candidate.
  Hy4 Q8_0 saved only 1–6% of stage time before paying for expansion. Retest by
  format: the Flash ternary result above went the other way at large row counts.

### Separate short follow-ups from full chunks

**Qwen3.8 resumed prompts and Qwen4 narrow verification.** Compare a small
one-wave tile with the bulk kernel at equal row counts but different output
widths and head counts. On Hy4, 128 rows took 1.33 → 0.48 ms, but 512 took
1.31 → 2.03 ms for the same projection (`b87e1129c`). Test both sides of the
workgroup crossover. Measure restored latency and verification separately.

**Gemma 4 MoE and NemoChonk Flash.** If a trace shows host planning waits,
replay recorded routes to bound the saving. For large batches, issue the router
first and fill the wait with independent projections (`070fb2eb0`). For tiny
batches with little expert reuse, compare one device tile per route against
grouping (`29e490a04`). Include skewed routes and count wasted rows. Skip this
experiment if planning is already off the critical path.

### Match attention reuse to the history

- **Gemma 4 and Laguna sliding layers:** try more key tiles per query load to
  cut barriers and rounds (`d5a24e50c`). Measure masked work near the start and
  at ring wrap. Test full layers separately. The Hy4 reduction order changed.
- **Qwen4 and NemoChonk Flash sparse layers:** if resident queries limit parallel
  work, stream them through local memory when probabilities no longer need it
  (`fd8cc8227`). Replay real selections. If successive pieces convert the same
  history, append only new keys to layer-local scratch within a chunk
  (`e1e7804ce`). For tiny tails, compare gathering only selected positions
  (`12e480106`). Keep the original cache authoritative. Test partial groups,
  page changes, restore and scratch reuse; measure memory at maximum context.

## How to decide a transfer

1. Search [experiment records](../../benchmarks/experiments/README.md) and the
   [frozen ledger](../../benchmarks/EXPERIMENTS.md). Follow the [optimization loop](../OPTIMIZATION.md).
   Measure `LLM.generate()` or `hipengine serve`, confirm variant and fallback,
   rank stage gaps in ms against a same-host comparator and state the recoverable
   share of request time. Use a replay only if it ranks real workloads reliably.
2. Start with cold prompts at 512, 1,024, 4,096, 16,384 and 32,768 tokens where
   supported, plus ragged lengths around dispatch thresholds. Separate repeated
   text, prefix hits and cold storage. Record prefill, time to first token,
   peak memory, decode and drafting separately. Single-token decode lacks the
   prefill row reuse; measure bytes and launches per token there.
3. Change one mechanism. Check against float64 within the precision class and
   run the [production quality gate](../EXECUTION-PROFILES.md) before promotion.
   Extend [all-position scoring](../../scripts/hy41_prefill_nll.py) to the target
   family. Hy4 was 0.0023 nats/token better than strict on the gate yet 0.0026
   worse than the previous kernels on 24 texts. Different references and samples
   answer different questions. Keep retrieval, code and multilingual cases.
4. Require repeatability on the same schedule. Compare cold and restored outputs;
   require identity for exact paths, report differences across arithmetic variants.
   In `2e844175e`, invisible ring slots with zero weight changed rounding by 0.004
   in logits. Zero-packing them restored exact cold/resumed results on the tested
   2,057-token prompt plus 100 tokens with and without drafting.
5. Alternate baseline and candidate on the same host, at least three measured
   runs each. Report medians and variability. Record model, GPU, route, shapes,
   stage and request deltas, quality, memory and keep/reject reason. Apply the
   [benchmark contract](../BENCHMARK.md) for publication. A kernel-only win,
   a fallback or a faster run that reused the prompt does not establish a transfer.
