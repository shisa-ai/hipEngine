---
status: current
owns: NemoChonk gfx1151 optimization campaign: measured baseline, ranked work items with owner files and gates, measurement contract, and closure criteria.
---
# NemoChonk gfx1151 optimization campaign

Snapshot: **2026-12-21**. Scope:
`mistralai/NemoChonk-Nano-95B-A7B-Preview` (snapshot
`9cd610c3f4de49ebdaed5ca745acee74757713d6`) on Strix Halo `gfx1151`.
The default path is the W8 dense trunk + checkpoint FP8 indexer/KV + native
MXFP4 routed experts (`production`); `strict` is the BF16 reference.

This campaign plan is seeded by a read-only source review of the local
reference clones `~/crucible-strix-halo` (`v0.51.3`, `b8d0cec`) and `~/faf`
(`2.1.0`, `28882c0`). Implementation and benchmark work landed from
2026-12-18 through 2026-12-21; the status board and measured progress below
carry the current evidence. The seed review itself made no GPU runs, model
downloads, or engine changes.

Every Crucible and faf throughput number below is **author-reported** and uses
that project's own prompts, packs, context settings and timing windows. The
hipEngine numbers are from committed release/benchmark artifacts. Weight
traffic figures are **computed estimates** from the documented geometry and
pack formats; effective bandwidth figures derived from them are **inferred**,
not measured.

## 0. Campaign objective and how to use this document

**Objective.** Make the NemoChonk `production` path on `gfx1151` the fastest
production-quality engine on the same host, with output quality no worse than
the comparators under hipEngine's model-quality gate. Start by closing the
measured decode and prefill gaps to Crucible and faf; do not stop at a
microbenchmark win that does not survive the full path.

**Work loop.** Pick the next open item in [§6](#6-ranked-work-items), state the
bet (stage, mechanism, expected ms saved, share of the remaining gap), make one
mechanism change, run the operator gate, run the same-host A/B, keep or delete,
and record the result. This is the loop in
[`OPTIMIZATION.md`](../OPTIMIZATION.md).

**Status board.** Update the status column as work lands. A row is not done
until its acceptance evidence is recorded.

| Item | Status | Next checkpoint |
| --- | --- | --- |
| Phase 0 baseline freeze | partial | Clean-tree model-quality gate PASS (`2026-12-21`); fresh baseline bench + 18-prompt task battery remain |
| P0-1 low-bit packed trunk | partial | Q4/Q5/Q6 G32 dense trunk and Q8 G32 router gate (decode rows <= 8) landed default-on; add Q8_G64 indexer/target head and full operator rows |
| P0-2 low-traffic heads | partial | Q4 G32 draft head + tuned exact screen with G32 Q5 coarse table landed default-on; Q4 coarse rejected (survivor explosion); two-stage/PCA shortlist remains |
| P0-3 MTP policy + suffix/tree | partial | Suffix lookup + per-position acceptance budget + 3-8 token expert dedup landed default-on; calibrated cost gate, tree masks and admission evidence remain |
| P0-4 GDP prefill | partial | Row-split eight-lane prefill landed; scalar 8-token chunked WY/UT rejected (56.5 vs 17.3 ms/layer); WMMA WY/UT or fused scan remains |
| P0-5 MXFP4 MoE prefill | partial | Panel W1/W2 + activation LUT + W2 strip repack + 128-thread W1 / 384-thread W2 panels landed; 4096 prefill panel MoE ~501 ms; XOR-swizzled tiles, pre-gather and scale planes remain |
| P1-1 packed dense prefill + chunks | partial | Expand/WMMA tile products, double-buffered packed tile products, rows_tile=128 and 16384 chunk landed; remaining: projection mapping and operator coverage |
| P1-2 decode fusion + streaming | open | Fuse projections/residual/MX glue, cold hints |
| P1-3 attention/indexer | partial | Panel index scoring + radix top-k + padded WMMA score exchange + sparse-attention Q fragment hoist + Bc=128 register-K WMMA sparse attention landed; long-context 32K qualification and remaining attention/indexer items |
| P1-4 serving/cache/concurrency | open | Suffix index, disk cache, scheduler policies |
| P2 hardening | open | Scale planes, strict Huffman path, parity matrix |

**Measured progress (2026-12-21, gfx1151, pinned checkpoint):** release
512-input/129-output workload prefill/decode = 1378.3/44.6 tok/s (v0.10.0
baseline 897.2/27.8). Prefill 512/4096/16384 =
1730.8/2378.4/2363.9 tok/s (final combined median of 3 after BN384 panels,
prefill reduction cleanup, double-buffered packed tile products, 128-row packed
tile products, padded WMMA attention score exchange, router top-k barrier
reduction, and sparse-attention Q fragment hoist) (16K indexer score 1454 ->
169 ms, top-k 805 -> 70 ms, MoE W2 1203 -> 1075 ms, sparse WMMA attention
808 -> 542 ms, single-request chunk 16384);
decode on the 5-token/24-token bench: AR 47.15 tok/s and MTP
depth 1/2/3/adaptive 61.16/62.19/61.14/61.90 tok/s all token-matching AR
(run-to-run spread ~1-2%).
Production quality gate on clean tree `42ea8031c` (Q8 router gate + Q5 exact
screen + packed trunk, after reverting the wide residual vectorization):
ΔNLL +0.00393 mean (limit +0.005), categories max +0.01280 (limit +0.02),
retrieval 16/16 both arms, deterministic, finite, structured-output/tool-schema
probes pass; artifact
[`benchmarks/results/2026-12-21-nemochonk-quality-gate-v0101.json`](../../benchmarks/results/2026-12-21-nemochonk-quality-gate-v0101.json).
The remaining gaps are MoE W1/W2 (2.31 s at 16K), gdp_in_proj (1.65 s),
sparse MQA attention (0.81 s), GDP recurrence (0.70 s), decode traffic/fusion,
and MTP draft/suffix work. Current 4096-token stage profile (event sum
1.492 s, wall 1.70 s): gdp_in_proj 368 ms, panel MoE 501 ms, dense/shared pair
~205 ms (near 40 TFLOP/s BF16 tile-product rate), GDP recurrence 150 ms,
sparse attention 101 ms, wide_write 71 ms, routed down/up 59 ms, gdp_conv
44 ms, o_proj/qkv/attn_o 79 ms, indexer score/topk 11 ms. Recent rejected
probes: wide residual read/write vectorization changed the RMSNorm reduction
order and failed the quality gate on mixed_ja_en (ΔNLL +0.02757 vs +0.02
limit; revert restored +0.01228), 2-token MoE dedup was neutral in a controlled
A/B (24.52 vs 24.49 ms for 2-row target forward), GDP LANES=4 rowsplit was
slower (23.1 vs 17.3 ms per 16K layer), and the 128-row packed activation tile
was slower; all are reverted and recorded in `benchmarks/EXPERIMENTS.md`.

**Normative reading.** [`OPTIMIZATION.md`](../OPTIMIZATION.md) (the loop),
[`EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md) §4 (operator and
model-quality gates), [`TESTING.md`](../TESTING.md) (RED/GREEN and tiers),
[`BENCHMARK.md`](../BENCHMARK.md) (what a published number carries),
[`ARCHITECTURE.md`](../ARCHITECTURE.md) (ownership and registry key), and
[`MODEL-NEMOCHONK.md`](../model-cards/MODEL-NEMOCHONK.md) (current model
contract and bring-up evidence).

**Reference clones.** `~/crucible-strix-halo` and `~/faf` are read-only. Do
not edit them. When porting, cite the source file and commit in the commit
message. Do not add backend or quant branches in dispatch; register a
`(backend, layer, quant, variant)` key and keep the unfused fallback.

## 1. Headline gap

| Engine / pack | Prefill | Plain decode (AR) | MTP / drafted decode | Concurrent |
| --- | ---: | ---: | ---: | ---: |
| Crucible `4.41 bpw` (`v0.50.0` sweep, current `v0.51.3`) | 2,515 tok/s @16K; 2,422 @32K | 53.65 tok/s greedy (`v0.46.7` direct bench) | 78.2 greedy / 76.5 sampled (MTP-5/3) | C=8: 194.3 / 187.2 agg |
| faf `speedy-ht4` (`2.1.0`) | 2,137 @16K; 2,089 @32K; 1,940 @128K | not published | 84.7 solo greedy EN mean; 78.7 All-6 | 4 slots: 125.8 agg (2.0.0 config) |
| faf `near_native` (`2.1.0`) | 2,005 @16K; 2,035 @32K; 1,915 @128K | not published | 70.5 solo greedy EN mean | — |
| hipEngine W8/FP8 (`v0.10.0` release) | 897.2 @512 median; 871.7 @4096 | 27.8 tok/s (512 in/128 out) | 32.9 tok/s short run; 32.62 on 9-prompt suite (47.28% acceptance) | C=8 AR 81.3; MTP 96.7 all-accepted, 59.8 distinct vs AR 74.3 |

Sources: hipEngine prefill/decode release row is
[`benchmarks/README.md`](../../benchmarks/README.md) and
[`benchmarks/results/2026-12-20-gfx1151-release/README.md`](../../benchmarks/results/2026-12-20-gfx1151-release/README.md);
4096 prefill, MTP and capacity-8 rows are in
[`MODEL-NEMOCHONK.md`](../model-cards/MODEL-NEMOCHONK.md) and
[`benchmarks/EXPERIMENTS.md`](../../benchmarks/EXPERIMENTS.md). Crucible and
faf rows are author-reported.

The gap is roughly **2.5x prefill and 2.4–3x MTP decode** against the published
rows. It comes from three independent causes that compound:

1. **More weight bytes read per token.** hipEngine keeps an 8-bit trunk plus a
   BF16 LM head with a Q8 coarse screen; Crucible/faf run a 4–6 bit packed
   trunk and a shortlist/low-rank head.
2. **Lower effective bandwidth / matrix utilization.** hipEngine launches many
   separate kernels, uses a sequential per-token GDP prefill recurrence, and a
   single MXFP4 WMMA tile shape for MoE prefill. Crucible/faf fuse projections
   into shared grids, use load-time panel/swizzled layouts, double-buffer LDS,
   and use matrix-unit kernels for GDP/MoE/attention.
3. **Speculation is expensive and shallow.** hipEngine's MTP draft step scans
   the full 262,144-row W8 LM head (~805 MB) for every draft token, caps depth
   at the checkpoint's 3, and has no suffix/lookup source or tree leaves. faf's
   two-stage head reads ~70–75 MB per draft step; Crucible's draft reads
   ~40–50 MB; both also get more tokens per target pass from deeper chains,
   suffix/lookup drafts and tree verification.

### 1.1 Active weight traffic per token (computed estimate)

Using the checkpoint geometry in `docs/NEMOCHONK_DESIGN.md` (40 blocks, 32 GDP
+ 8 DSA, 28 MoE + 4 dense, 512 experts top-10, 262,144×3072 head) and each
engine's format. Totals exclude activation traffic, KV/index reads, and
draft-head traffic.

| Engine path | GDP body | DSA body | Dense + shared + routed proj | Router gate | Routed experts (MXFP4) | LM head | Total MB/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hipEngine W8 trunk + Q8 screen | 1,972 | 230 | 1,183 | 88 | 936 | 805 (screen) | **5,214** |
| hipEngine W8 trunk + BF16 head | 1,972 | 230 | 1,183 | 88 | 936 | 1,611 | **6,019** |
| Crucible `4.41 bpw` + Q4 screen | 1,029 | 179 | 712 | 44 | 936 | 428 (Q4 screen) | **3,327** |
| Crucible `4.41 bpw` full head | 1,029 | 179 | 712 | 44 | 936 | 654 (Q8/Q6) | **3,554** |
| faf `speedy-ht4` + 2-stage head | 981 | 129 | 635 | 44 | 936 | 75 (PCA Q4 + gather) | **2,801** |
| faf `near_native` + 2-stage head | 1,963 | 230 | 1,183 | 44 | 936 | 75 | **4,430** |

hipEngine's default release path reads the Q8 coarse screen and rescores
survivors with the BF16 head, so its active target-head traffic is the 805 MB
screen row, not the full BF16 head row. Its draft head is a separate W8 copy of
the full 262,144-row head (~805 MB per draft step).

This is why the packs matter before any kernel work: hipEngine's active decode
traffic is ~1.6x Crucible and ~1.9x faf `speedy-ht4`. The gap in effective
bandwidth is real too: hipEngine AR at 27.2 tok/s moves ~5.2 GB in ~36.8 ms
(~142 GB/s effective on a ~273 GB/s theoretical bus), while Crucible AR at
53.65 tok/s moves ~3.3 GB in ~18.6 ms (~178 GB/s). Crucible/faf therefore get
both **fewer bytes** and **more bytes/s**.

## 2. How Crucible gets its speed

### 2.1 Load-time packing of every dense projection, with quality kept per bit

`engine/model/nemochonk/weights.h` (`ProjectionBits`, `PackG64`, `PackLow`) and
`docs/NEMOCHONK_DESIGN.md`:

- **Per-projection bit allocation at load time.** GDP input (concatenated
  `wq/wk/wv/wo_gate`) is Q4; GDP output and DSA q/k/v/o are Q6; dense/shared
  FFN and routed-down are Q5; router/indexer and the first 65,536 head rows are
  Q8_G64; the remaining head rows are Q6; MTP projections are Q4. Total
  `4.41 bpw` (52.69 GB text+MTP) with author-reported KLD 0.01101 nats
  (96.9% top-1) over 162 rows vs its exact path, and 0.01315 over 288 OOD rows.
- **Fitted scales, not RTN.** `kernels/g32.h` `PackLowGroups` fits a signed
  BF16 scale per 32 weights with 9 trial scales and warp-shuffle reductions
  (least-squares fit on the quantized codes); `kernels/g64.h` `PackGroups`
  uses a per-64 scale for Q8. `PackLow` supports Q4/Q5/Q6 with a split bit
  plane for the high bits.
- **Experts stay native MXFP4** (codes untouched), but UE8M0 scales are packed
  in memory (`kernels/expert_scales.h`): W1 stores a base exponent plus twelve
  2-bit deltas per word; W2 stores sixteen 2-bit deltas from 119; tagged words
  escape to a raw block for outliers/collisions. This cuts scale traffic and
  keeps scales in a few cache lines.
- **Exact mode exists.** `CRUCIBLE_EXACT=1` keeps raw scales and BF16/MXFP8
  projections for comparison; the packed path is the default.

### 2.2 Decode kernels: fused dequant+GEMV, streaming hints, row batching, dedup

`engine/model/nemochonk/kernels/decode.h`, `g32.h`, `g64.h`, `fused_decode.h`:

- **Register-level dequant in the dot loop.** E2M1 nibbles unpack through
  `__builtin_amdgcn_perm` LUTs to `half8`; Q4/Q5/Q6/Q8 codes unpack 16 at a
  time from aligned 64-bit loads (`Block::Value`) and accumulate with FP32
  scale applied once per 32-value group. No dequantized weight copy in global
  memory.
- **Cold streaming loads.** `StreamRsrc` + `__builtin_amdgcn_raw_buffer_load_*`
  with `kCold` cache hint for weights that are read once per token; scales are
  read as packed quads and expanded with `expert_scales::ExpandQuad`.
- **Batch rows share a weight pass.** `Rows` template specialization covers
  1..16 rows (`DecodeWidth`), with `Count` routes per expert wave; 32-row
  batched decode (`kPackedRows=32`) for multiple slots. The four-adjacent-lane
  `ExpertFold` uses DPP/perm-lane reduction to keep exact reduction order.
- **Repeated expert IDs across rows are merged** (`ExpertBody<..., Merge=true>`
  uses ballots to find 2–4 slots selecting the same expert and computes them
  in one weight read).
- **Fused grids hide launch gaps.** `fused_decode.h` `InputProjections` puts
  independent projections that share an input into one kernel grid: GDP
  QKV/gate + Q8 decay/beta + DSA index/key/value + next shortcut down + gate.
  `WideMx` fuses the wide residual read/write with MX activation preparation;
  `ProjectExperts` fuses routed W1 and shared W1 in one dispatch;
  `ProjectWide`/`ProjectPair` fuse shared W2 + routed W2 + the next wide read.
- **Lossless Huffman BF16 path** (`kernels/huffman*.h`) for the exact/strict
  head and lossless projections: BF16 rows are entropy-coded in memory and
  decoded in LDS inside the GEMV, so even the strict path reads fewer bytes.

### 2.3 Vocabulary head screening and the draft head

`kernels/head_screen.h`, `gpu_forward.h`, `batch_forward.h`:

- **Exact target screening.** A per-row Q4 table (262,144×3072 Q4 ≈ 402 MB,
  plus per-row BF16 scales and a residual radius) scores the vocabulary first.
  A Cauchy-Schwarz bound plus a rounding allowance proves an ID cannot beat an
  exact candidate; survivors are recomputed with the original Q8/Q6 projection.
  Full-logit requests repeat the full projection from the saved hidden vector.
  The doc reports 0.011 nats KLD and exact winner parity in the operator gates.
- **Draft head is tiny.** Only the first 16,384 IDs use a Q4 draft head; each
  remaining band of 32 IDs contributes one candidate ranked by the previous
  committed row (coarse scores allowed for ranking only); the selected ID is
  scored with target weights. That is ~24k rows of work per draft step instead
  of a full 262k-vocab scan.
- **MTP policy.** Single slot defaults to MTP-5 greedy / MTP-3 sampled; exact
  verification by the target sampler (including a keyed random `p_i/(-log U_i)`
  vendor sampler). `--lookup 7` adds a suffix-copy draft source (default 0,
  enabled by the HTTP scheduler on speculative requests). With one slot and the
  vendor sampler, a full MTP-3 window can use a **2-branch tree**: one extra
  leaf at the root and another at the first proposal, up to 7–8 target rows;
  sparse queries exclude siblings, dense queries pack ancestors, and the target
  selects the surviving leaf. GDP snapshots make rollback cheap.
- **Multi-slot.** Up to 32 target rows concatenated in request order; the trunk
  and head share weight reads across rows; the GDP kernel advances one head per
  slot in token order; W1/W2 share one route permutation across slots without a
  host sync. At six or more active requests the default path skips MTP and
  keeps the draft cache current.

### 2.4 Prefill kernels: panels, double-buffered LDS, packed activation reuse

`kernels/panel.h`, `tiled.h`, `prefill.h`, `g64.h`, `gdp.h`:

- **Load-time panel/striped layouts.** Q8_G64 uses 32-row panel layouts
  (`PanelOffset`) and transposes 128-byte strips for K=4096 projections to avoid
  channel hot spots; MXFP4 experts use a striped W2 layout (`W2Offset`) and
  route tiles coalesce up to 64/128 rows of one expert per weight pass
  (`GroupKernel`, `TileBound`).
- **Weights decode into WMMA fragments, not global memory.** `Q8G64Prefill`
  reads 16 int8 codes as `U32x4` and converts directly to a BF16 `short16`
  fragment; `PanelStage stages[2]` double-buffers LDS so the next K strip loads
  while the current one does WMMA; `PanelExpert` uses a `BfTable` LUT per
  MXFP4 scale byte.
- **Activation reuse across W1/W2.** `PanelExperts` runs W1 with a 128-row panel
  and writes a packed BF16 activation layout for W2 (`StoreActivated`,
  `RoundActivated`), so W2 consumes the same panel layout without a
  repack/transpose. A 65,536-entry activation LUT replaces tanh per route.
- **Prefill shape policy.** Default mode processes up to 4,096 prompt rows per
  pass; unaligned chunks split into `(m/512)*512` aligned rows plus a tail;
  long prompts use 16,384-row launches with the last short part joined in.
- **GDP prefill is one fused, register-resident kernel per head.**
  `kernels/gdp.h` `scan_body`/`FusedScan`: 512 threads per head, state matrix
  in VGPRs (`state[values][4]`), convolution taps and norm weights in
  registers, 8-token tiles prepared in LDS, and conv1d+SiLU, decay/beta, L2
  norm, 3-Householder update, gated RMSNorm fused in the same launch. It
  supports batched windows, snapshots and tree branches in the same kernel.

### 2.5 DSA/indexer and serving

- `kernels/dsa.h`: packed `DsaKvRow` = 256+256 FP8 bytes + 4 FP32 scales (528 B)
  and separate 64-row index pages; split-K MQA with partial merge; panel index
  scoring uses six WMMAs on balanced base-64 digits to recover the exact FP8
  dot product, with 16K-key windows sized for the 32 MiB MALL; radix top-k
  selection.
- Serving (`engine/serve/batched_serve.h`): lookup index on speculative
  requests, interleaved decode (one decode pass before each 512-row chunk when
  another slot is decoding), near-done decoder gets up to 32 extra steps or
  750 ms, host snapshot cache + slot resume, and a 512-token tail recompute
  boundary between prompt and decode reduction orders.
- `docs/how-it-got-fast.md`: lookahead prefetch on a second stream reads the
  next weights into the 32 MiB MALL while main kernels run (1.15–1.21x on a
  layer-sized chain; no gain at ≥4 MiB chunks).

## 3. How faf gets its speed

### 3.1 Two production packs with different precision/speed tradeoffs

`docs/WEIGHTS_MISTRAL5_NANO.md`:

- **`speedy-ht4`** (50.34 GiB): native MXFP4 experts + Block-16 LDLQ + QTIP
  Hadamard Trellis (`HT4`, 4.0 bpw) on the dense/GDP/attention/shared body +
  `Q8_G64` on `latent_proj`, `lm_head`, `mtp` and `tok_embeddings`. Author KLD
  0.00897 WT2 / 0.01617 OOD (96.76% top-1).
- **`near_native`** (52.01 GiB): Q8_G64 across the body, KLD 0.00202 / 0.00336
  (98.68% top-1).
- **`vision.faf`** 3.11 GiB Pixtral BF16, loaded by default.

### 3.2 Decode: split-K HT4/Q8 kernels, 0-ULP across M, fused transforms

`kernels/linear_ht4.hip`, `ht4_device.hpp`, `wmma_gemm.hpp`, `linear_q8.hip`:

- **HT4 decode** (`linear_ht4_decode_kernel`): MR=1..8 row specialization with
  8 split-K waves per output tile, software-pipelined weight prefetch across K
  tiles, hash-based trellis codebook decode to FP16 pairs, `DualTile` computes
  gate and up in one weight pass. M=9..16 uses an LDS-staged single-pass kernel
  so weights are read once; the decode path is bit-identical (0-ULP) across
  M=1..16, which keeps AR/MTP parity.
- **Q4/Q5/Q6/Q8 decode** (`linear_q4/q5/q6/q8.hip`, `q_device_common.hpp`):
  `v_dot2_f32_bf16` (`__builtin_amdgcn_fdot2_f32_bf16`) on BF16 pairs, packed
  `P16` layout for 16-row tiles, split-K per output row, fused gate/up SwiGLU
  kernels, combined `h` output with expert RMSNorm.
- **Fused transforms.** HT4 linear works in a rotated (FWHT-128) basis:
  `gdp_gated_rmsnorm_fwht128_in_f16` fuses the gated RMSNorm and the input FWHT
  for `gdp_wo`; `fwht128_out_clamped_relu2_fwht128_in_f16` fuses the output
  transform, clamped-ReLU² and the next input transform between shared W1 and
  W2. `gdp_front_from_ht4` fuses the GDP conv/decay/beta front end with the
  HT4 output transform for T≤16.

### 3.3 Prefill: WY/UT GDP, raw-code WMMA, specialized MXFP4 grouped tiles

- **GDP WY/UT chunked WMMA prefill** (`kernels/gdp.hpp`): Householder-3
  Gated DeltaProduct in chunks of BT=10 via WY/UT factorization on the matrix
  units, 8 waves, 0 spills, strip length 510 tokens so `gdp_front` →
  `gdp_wy_wmma_prefill` stays resident in the 32 MiB MALL (~16.4 MiB).
  `gdp-precision = half-u` (F16 hi+lo on U/PU/K^T U) is ~1.62x faster than the
  exact sequential scan; `half` is ~1.83x. Default config is `half-u`.
- **Dense WMMA with raw codes in LDS** (`kernels/wmma_gemm.hpp`): stage Q4/Q8
  codes as BF16 in LDS and apply group scale/min to the FP32 accumulator
  (`acc += s * Σ bf16(x)·q + m * Σ bf16(x)`), avoiding a dequantize+round per
  element; or an F16 dequant path. HT4 large-M WMMA uses BM=64/128, BN=128,
  BK=32, with fused gate+up SwiGLU staging x once (`linear_ht4_wmma_swiglu_kernel`).
- **MXFP4 grouped prefill** (`kernels/moe_mxfp4.hip`): one route grouping for
  W1/W2; pre-gather x (`mxfp4_pregather_x_kernel`); weight tile decoded once
  per tile of up to 64 or 128 rows; multiple tile shapes selected by
  rows-per-expert (`64x64 2x2`, `128x64 1ts/4ts`, `128x128 bk32/bk64`,
  256 threads, 16–32 KiB LDS); XOR-swizzled LDS for 0 bank conflicts and
  0-ULP parity with the simple kernel; software-pipelined K loop; combine
  fused with expert RMSNorm.
- **Small-T paths**: `T >= 17` uses grouped WMMA; `2 <= T <= 16` uses a
  deduplicated gather/combine (each expert read once for repeated routes);
  `T=1` uses the 8-lane per-row decode kernel. `dedup` and `M=1` are
  bit-identical.
- **Chunking**: solo `chunk = 8192`, `chunk-shared = 512`, `prefill-yield = 4`
  with a DRR GPU arbiter; 3D+1P mixed decode rose from 5.61 to 14.31 tok/s/slot
  after the `chunk-shared=512, prefill-yield=4` default. `chunk` is chosen at
  the RDNA 3.5 compute-saturation knee; `chunk-shared` keeps enough rows per
  expert (~20 tokens/expert at 1024) while bounding decode ITL.

### 3.4 MTP: two-stage Act-PCA heads, calibrated cost gating, suffix drafting

`kernels/draft2s.hip`, `runtime/act_pca.cpp`, `serve/mtp_calib.cpp`,
`serve/suffix_draft.hpp`, `serve/engine.cpp`, `docs/CONFIGURATION.md` §4–5:

- **Two-stage vocabulary heads.** At first startup, capture ~1,022 real BF16
  hidden states and compute an orthonormal rank-512 basis `E[512, 3072]`
  (FP64 dual-Gram eigensystem), cached as `draft2s_pca_r512.bin` (~2.6 MB).
  Stage 1 projects `x_r = x·E^T`; Stage 2 scores compressed Q4 (`G=64`)
  projection weights over the vocabulary and shortlists top `M_cand` rows with
  a zero-overflow two-pass 24-bit radix histogram; Stage 3 runs exact Q8 gather
  dots on only the shortlisted rows. Draft: `M_cand=512, cap=1024` (~74 MB for
  the full 248k Qwen vocab; ~35 MB with `en` filter), cuts draft step latency
  30–44% (1.28→0.88 ms on Qwen) and raises draft top-1 vs Q8 from 96.5% to
  100%. Verify: `M_cand=1536, cap=2048` (~74 MB vs 676 MB full Q8), saves
  2.2–2.7 ms per verify round (+6–12% end-to-end tok/s). Auto-fallback to full
  Q8 for `top_k=0`, `top_k>20`, grammars, `logit_bias`, FP32.
- **MTP policy.** Default `mtp-draft = 7`, margin 1.5 with escalating slope
  0.08 per step, `mtp-gate-rule = cost`, `sampled-gate = cost`: startup
  calibration measures draft/verify latency grids on the actual GPU
  (`mtp_calib.cpp`), and each step compares expected emitted tokens per ms
  against the calibrated verify cost curve with an online Renewal-Reward EMA.
  Multi-slot draft depth is capped to `max_verify_rows / n - 1` (16 verify rows
  total for Mistral 5; 2 slots → 7, 3 → 4, 4 → 3).
- **Lossless suffix drafting** (`suffix_draft.hpp`): per-slot LZ77-style hash
  chains over the prompt + generated history; a suffix match agrees with the
  MTP head's first draft, then replaces the chain with the copied continuation.
  A per-position Beta-smoothed `SuffixAcceptance` model chooses the draft length
  maximizing expected emitted tokens per verify millisecond; `strip_line_numbers`
  creates a lookup view that ignores tool-output line prefixes. Defaults:
  `suffix-draft-max=10`, `suffix-min-match=4`. Published agentic suite gains:
  +7.1% geomean on Qwen4, +3.9% on Flash-Next; up to +28% on rewrite/refactor
  turns. Drafts are verified by the target (greedy argmax or Leviathan with
  point-mass q), so they never change output.
- **Lossless draft vocab filter** (`mtp-vocab-filter=en`): prunes non-English
  blocks from the draft head only (93,294 of 248,320 rows on Qwen); full
  verifier untouched. Q4 footprint 161.1→134.3 MB, draft step 1.58→1.28 ms.

### 3.5 Attention, KV8, and serving

- **DSA prefill WMMA v2** (`kernels/attention_mqa.hip`): 256 threads, Bc=128
  keys/iteration, zero `s_K` LDS (K loaded direct to registers with half-wave
  shuffle packing and software prefetch), 256B-contiguous V reads into LDS,
  streaming `topk_idx` loads, ≤24 KiB LDS (2 workgroups/CU), 0 spills.
- **KV8** (`kernels/kv8.hip`): asymmetric 8-bit KV with per-channel K scales
  over 32-row groups and per-block V scales; tail rows kept in a spare buffer
  and committed on keep; verify can swap the whole tail on full accept.
- **Multi-tier prompt cache** (`docs/CONFIGURATION.md` §2.8): RAM hot snapshots
  plus NVMe `O_DIRECT` delta checkpoints, memory governor (`low-memory=adapt`),
  write throttling and free-space floors.
- **Concurrency** (`docs/BENCHMARKS.md`): 4 slots, 3D+1P prefill/decode
  isolation via DRR `GpuArbiter` with `chunk-shared` and `prefill-yield`.

## 4. Where hipEngine loses time now

### 4.1 Decode (27.8 AR / 32.9 MTP vs 78–85 MTP)

- **Weight bytes:** W8 trunk with Q8 coarse screen + BF16 rescore is ~5.2
  GB/token vs ~3.3 GB (Crucible) and ~2.8 GB (faf speedy). GDP `gdp_in_proj` alone is 1.97 GB at
  W8 vs ~0.9–1.0 GB at Q4/HT4. This is the single largest term in decode.
- **Draft head:** every draft token reads the full 262,144×3072 W8 LM head
  (~805 MB) for argmax (`ensure_w8_lm_head`, `argmax_logits`); faf's two-stage
  draft reads ~70–75 MB, Crucible's ~40–50 MB. At depth 3 the extra draft steps
  are a large fraction of the cycle, which is why hipEngine's own experiments
  found depth 4–5 slower and why adaptive MTP only uses depth 1/3.
- **Target head:** the exact greedy screen uses a Q8 coarse table (~805 MB)
  plus BF16 rescore; a Q4 screen (Crucible) or rank-512 PCA shortlist (faf)
  reads 2–11x less.
- **Fusion/launches:** hipEngine issues separate kernels for wide residual
  read/write, RMSNorm, MX prep, copies (`_copy_rows` for q/k/v), each
  projection, and MoE stages. Crucible packs independent projections into one
  grid and fuses residual/MX prep and shared/routed W1/W2. The 2026-12-18
  profile found single-token GPU-busy 99.87% (AR GPU event sum 1319.9 ms vs
  1321.6 ms wall; 2026-12-18 GPU-busy entry in `benchmarks/EXPERIMENTS.md`), so
  host launch overhead is not the issue; the per-kernel memory traffic and wave
  utilization are.
- **Multi-slot MTP regression:** on distinct prompts at width 5–8, MTP is
  0.89–1.04x AR. Width-8 caps depth at 1; the shared cycle depth/AR fallback
  helps but does not fix the underlying cost of verifying/drafting wide batches.

### 4.2 Prefill (871–897 tok/s vs 2,137–2,515)

- **GDP recurrence is a sequential token loop.** Both
  `nemochonk_gdp_recurrence_prefill_bf16_kernel` (one warp per value row,
  block-wide `__syncthreads` per token) and
  `nemochonk_gdp_recurrence_prefill_rowsplit_bf16_kernel` (four lanes per value
  row, four-token double-buffered LDS window, four waves per block) still
  advance the recurrence one token at a time. 32 GDP layers make this a large
  serial component. faf uses a chunked WY/UT WMMA prefill (1.62–1.83x faster
  than its own sequential scan); Crucible fuses conv/decay/beta/L2/gated-RMSNorm
  into a register-resident 512-thread-per-head scan with 8-token tiles.
- **MoE prefill kernel is a single simple WMMA tile.** hipEngine's sorted
  MXFP4 WMMA kernel uses 128 threads, BN=128, BK=64, 16-row tiles up to 64
  rows, decodes MXFP4 into BF16 shared memory every K block, and has no
  double-buffering, XOR swizzle, tile-shape selection, pre-gather, or fused
  combine/norm. The 2026-12-19 profile put sorted MoE at ~1.06 s of ~2.95 s
  wall at 4096 tokens (~36%; 2026-12-19 single-request chunking entry in
  `benchmarks/EXPERIMENTS.md`). faf has 4
  tile shapes (64×64, 128×64, 128×128 BK32/64), XOR-swizzled LDS,
  software-pipelined K, raw-code LDS + FP32 accumulator scales, pre-gather,
  dedup small-T and fused combine+norm; Crucible has 128-row panels, scale
  LUTs, packed activation reuse and shared W1/W2 panel layout.
- **Dense prefill uses BF16 weights for most shapes** and separate
  activation/wide-residual kernels. Crucible/faf run 4–6 bit weights through
  WMMA panels and fuse gate/up+SwiGLU or the output/input transforms.
- **Chunk size:** single-slot chunk is 2048 (`MAX_PREFILL_TOKENS = 2048`,
  `single_request_max_prefill_chunk_tokens = 2048`); a 4096-token prompt takes
  two full weight passes. Crucible uses 4096-row passes (16K-row launches for
  long prompts) and faf uses 8192 solo. Larger chunks also improve MoE expert
  row density and amortize weight reads. Any new chunk size must be checked for
  workspace memory, decode ITL under concurrency, and schedule-dependent
  logits.
- **Attention/indexer:** hipEngine's dense FP8 WMMA attention is ~125 ms at
  4096 (~4%; 2026-12-19 dense MQA prefill entry in `benchmarks/EXPERIMENTS.md`);
  the sparse path now uses a Bc=128 register-K WMMA kernel, while the dense
  path and Crucible's WMMA-emulated FP8 panel indexer remain open for
  long-context scaling.

### 4.3 MTP and serving

- Max depth is the checkpoint's 3, with binary adaptive depth 1/3, group depth
  shared across the batch, no tree, no suffix/lookup drafts, no calibrated
  margin/cost gate, no calibrated verify curve. Sampled MTP keeps host logits
  (greedy uses the device screen).
- Explicit-only MTP admission (`automatic_eligible=False`) because
  mixed-acceptance batches at widths 5–7 lose to AR. The model plugin declares
  `max_candidate_count=3` and `max_group_rows=8`; a target-only AR fallback
  exists at widths 4–7.
- Prefix reuse is 512-token radix entries with paged KV; no multi-tier NVMe
  delta cache, no suffix index per slot, and no DRR prefill-yield arbitration
  beyond the existing scheduler policies (`protect_decode`, `protect_ttft`,
  `fair`, `token_budget`) and 512-row concurrent chunks.

## 5. Measurement contract and campaign rules

### 5.1 Frozen inputs

| Field | Value |
| --- | --- |
| Host / GPU | Ryzen AI Max+ 395 / Radeon 8060S, `gfx1151` (record kernel, ROCm, clock policy, machine ID per `CROSS-ENGINE-PROTOCOL.md`) |
| Model | `mistralai/NemoChonk-Nano-95B-A7B-Preview`, snapshot `9cd610c3f4de49ebdaed5ca745acee74757713d6`; local copy `/models/NemoChonk-Nano-95B-A7B-Preview` on the current Strix host |
| Backend / quant | `hip_gfx1151`, default `production` (W8 trunk, checkpoint FP8 indexer/KV, MXFP4 experts), `strict` BF16 reference |
| Context / capacity | 4096 context for the canonical bench; capacity 1 for single-request rows, capacity 8 for serving evidence; record any override |
| Reference clones | `~/crucible-strix-halo` at `v0.51.3` (`b8d0cec`), `~/faf` at `2.1.0` (`28882c0`) — read-only |
| Comparator packs | **Not downloaded** in this workspace. A same-host comparator run requires pulling Crucible's `nemochonk` pack and faf's `Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf` pack (or building them) and recording pack identity. Until then, Crucible/faf numbers are author-reported external context, not a same-host comparison. |

Pack acquisition when the comparison phase starts: `crucible pull nemochonk`
for Crucible; pull `Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf` for faf. Record
the pack revision/hash and disk usage with the comparison artifact.

### 5.2 Baseline and per-change commands

Run the narrowest validation tier that covers the change
([`TESTING.md`](../TESTING.md) §6). The canonical NemoChonk commands are:

```bash
# Whole-model benchmark: prefill lengths, AR, fixed/adaptive MTP, decode profile.
python3 scripts/nemochonk_bench.py \
  --model <snapshot> \
  --prefill-lengths 512,1024,4096 \
  --decode-tokens 24 \
  --mtp-depths 1,2,3 --mtp-adaptive \
  --repeats 3 \
  --output benchmarks/results/<date>-nemochonk-<change>.json

# Model-quality gate (gold NLL, long retrieval, repeat determinism,
# structured/tool refusal probes). Use --repeats 3 for a promotion gate;
# --repeats 1 is a quick diagnostic only.
uv run python scripts/nemochonk_quality_gate.py \
  --model <snapshot> \
  --repeats 3 --max-sequence-length 20480 \
  --output benchmarks/results/<date>-nemochonk-quality-gate.json

# Task battery (not covered by the script above): run the committed 18 prompts
# (10 mtpbench-code-general-ja + 8 gdn-prefill-category-heldouts) and record
# code execution/tests, multilingual and tool-schema results against strict.

# Serving evidence across resident widths 1-8.
python3 scripts/nemochonk_mtp_serving_evidence.py \
  --model <snapshot> --capacity 8 --decode-tokens 32 \
  --output benchmarks/results/<date>-nemochonk-mtp-serving.json

# Multi-request prefill batching / TTFT.
python3 scripts/nemochonk_prefill_batch_bench.py --model <snapshot> --repeats 2

# Long-context chunk equivalence, paged KV pressure, prefix TTL.
python3 scripts/nemochonk_long_context_qualify.py --model <snapshot> --context-length 8192

# Targeted operator/unit/GPU tests (add the new kernel's test file).
uv run pytest tests/test_unit_nemochonk.py tests/test_unit_nemochonk_mistral_parity.py \
  tests/test_gpu_nemochonk.py tests/test_gpu_w8a16_rowtile4.py
```

Suggested new test files for campaign work (use the existing
`tests/test_<tier>_<subject>.py` naming): `tests/test_unit_nemochonk_pack.py`,
`tests/test_gpu_nemochonk_packed_trunk.py`,
`tests/test_gpu_nemochonk_heads.py`, `tests/test_gpu_nemochonk_suffix_mtp.py`,
`tests/test_gpu_nemochonk_gdp_prefill.py`, and
`tests/test_gpu_nemochonk_moe_prefill.py`.

Profile a stage with a cached build; prebuild before profiling so `rocprofv3`
never spawns `hipcc`:

```bash
hipcc --version > /tmp/hipcc-version.txt
export HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipcc-version.txt
python3 scripts/nemochonk_bench.py --model <snapshot> --prefill-lengths 4096 --repeats 1
HIPENGINE_REQUIRE_CACHED_BUILD=1 rocprofv3 --kernel-trace \
  --output-format csv -d /tmp/nemo-trace -- \
  python3 scripts/nemochonk_bench.py --model <snapshot> --prefill-lengths 4096 --repeats 1
```

Confirm the user path selects the change through `hipengine.LLM.generate()` or
`hipengine serve` and record the selected variant and fallback reason. A win
the default path never selects is not a win.

### 5.3 Gates and decision rules

- **Operator gate (every kernel change, every iteration).** Compare against a
  float64 NumPy reference in `hipengine/kernels/cpu_reference/` on the same
  quantized inputs. Bounds: FP32 operands/FP32 accumulate `<= 1e-5`; F16
  operands/FP32 accumulate `<= 2e-3`; BF16 operands/FP32 accumulate `<= 8e-3`;
  integer MMQ with declared activation quantization `<= 1e-5`. Also require
  finite outputs, max-abs reported, shapes 1, 7, 33, 4,096, tile boundary ±1
  and ragged tails, and the strict fallback still registered. Do not loosen a
  bound per kernel.
- **Model-quality gate (at promotion, not per iteration).** Compare
  `production` with `strict` on the same artifact, quant and KV policy. Mean
  ΔNLL `<= 0.005` nats/token overall and `<= 0.02` in every category; retrieval
  preserves or improves correct gold answers; task battery passes at least as
  many items as `strict` minus at most one item or 2%; three identical repeats
  under the same schedule are deterministic and finite; ownership surfaces are
  exact. See [`EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md) §4.2.
  `nemochonk_quality_gate.py` covers the likelihood, retrieval and repeat
  checks plus supported structured-output/tool-schema request and render
  wiring and the named refusal for unsupported tool-call constraints; it lists
  the task battery and full structured-output/tool-schema generation under
  `not_covered`. Run the committed 18-prompt task battery and the current
  structured-output/tool-calling qualification separately and record both in
  the gate evidence.
- **Same-host A/B.** Run different profiles in separate processes on
  the same host, alternating order, at least three measured runs each, median
  reported. A microbenchmark gain must survive the full path. Never compare
  absolute rates across independent hardware lanes.
- **Output identity.** Cross-profile token/logit differences are diagnostics,
  not a rejection reason. Require identity only for `strict` reproducibility or
  an explicitly exact rewrite. Within one candidate, MTP must remain lossless
  relative to AR under the same target arithmetic (greedy and sampled token
  parity, tree vs serial, rollback/replay, prefix reuse).
- **After the investigation.** A kept win becomes the default in the `fast` plan and
  then `production` after the model gate; delete the losing route unless
  rollback or bisection needs it. Record concluded sweeps in
  [`benchmarks/experiments/`](../../benchmarks/experiments/README.md) and delete
  rejected code. Decisions, blockers and handoffs get one worklog entry.
- **Flags are a cost.** Prefer no flags. Any rollback lever defaults to the
  production behavior and gets a [`REFACTOR.md`](../REFACTOR.md) entry naming
  its removal condition. Delete experiment toggles when decided.
- **No identity gates, no prompt conditioning.** Capability is the only
  admission question. Never branch on model name/path/hash, prompt text, token
  IDs or fixture identity. Calibration caches are provenance and validation
  inputs, not admission gates.

### 5.4 Prior NemoChonk experiments (do not repeat unchanged)

Search `benchmarks/experiments/` and the frozen `benchmarks/EXPERIMENTS.md` before
trying a mechanism. The relevant closed rows as of this snapshot:

- **Depth 4/5 MTP** (2026-12-19) was rejected for token mismatch and lower
  speed. Current code also clamps depth to the checkpoint's `mtp.depth = 3`.
  Re-open only after P0-2/P0-3 make draft/verify cheap and the mismatch is
  explained.
- **Context-length-aware adaptive depth** (2026-12-19) and **draft confidence
  gating** (2026-12-19) were rejected for speed/category regressions. Do not
  rerun the same controllers unchanged.
- **Grouped MXFP4 accum staging for 2 rows** (2026-12-19) and **four output
  rows per warp** (2026-12-19) were rejected for speed.
- **Sorted MXFP4 coalesced two-thread-per-row staging** (2026-12-19) and
  **K-tile raw weight prefetch** (2026-12-19) were rejected for speed. P0-5
  must change the mechanism, not repeat these.
- **Dense 128x128/256x128 BF16 tiles** (2026-12-19) were rejected for
  speed/spills; **deep-shape W8 128x64 dispatch** (2026-12-19) was rejected.
  Re-measure only with a changed tile mechanism.
- **HIP graph capture** (2026-12-18) was rejected: host dispatch is hidden
  under the GPU-busy path. Do not spend the campaign on graph capture.
- **Kept entries to preserve:** exact LM-head screen (2026-12-19), W8 rowtile
  2-4 (2026-12-19), adaptive depth + resident batching + width-4-7 AR fallback
  (2026-12-19), sorted MoE route/grouping (2026-12-18), GDP rowsplit/parallel
  recurrence (2026-12-18), sparse indexer/MQA prefill (2026-12-18), wide
  residual fusion (2026-12-18), prefill chunk 2048 (2026-12-19).
- **Gate state:** many rows marked "kept" after 2026-12-18 say "production
  quality gate pending". The retained gate artifact is
  [`benchmarks/results/2026-12-18-nemochonk-quality-gate.json`](../../benchmarks/results/2026-12-18-nemochonk-quality-gate.json).
  Phase 0 below re-runs the gate on current `main`; do not treat a pending row
  as promoted until that evidence exists.

## 6. Ranked work items

Ordered by expected end-to-end gain per unit of risk. P0 items move the
headline number; P1 closes the remaining gaps and hardens serving; P2 is
optional hardening.

### P0-1. Add a load-time low-bit packed trunk (Q4/Q5/Q6 G32 + Q8_G64)

**Status:** partial. Q4/Q5/Q6 G32 dense trunk and Q8 G32 router gate (decode
rows <= 8) landed default-on; Q8_G64 indexer/target head and full operator rows
remain. **Depends on:** Phase 0 baseline.

**Adopt.** Crucible's `ProjectionBits` mapping and `PackLowGroups`
least-squares scale fit; faf's `Q8_G64` group layout and raw-code-in-LDS WMMA
idea.

**Why.** `gdp_in_proj` alone is 1.97 GB/token at W8; the full trunk is ~5.2
GB/token. A 4–6 bit packed trunk is the largest decode lever (computed estimate:
~5.2→~3.3 GB/token, ~1.5–1.9x less active traffic).

**Owner files.** `hipengine/loading/nemochonk.py` and a new
`hipengine/loading/nemochonk_pack.py` (packer/formats);
`hipengine/runtime/nemochonk_device.py` (`_maybe_quantize_bf16`,
`_w8_trunk_key`, `_gemm_bf16`, `NemochonkDeviceWeights`);
`hipengine/kernels/hip_gfx1151/nemochonk.hip` + `.py` (or a new
`hip_gfx1151/packed_linear.hip` + `.py`); keep
`hipengine/kernels/hip_gfx1100/quant/w8a16_linear.{hip,py}` as the W8
fallback. Register the new kernels through the existing registry/glue; do not
add backend/quant branches in dispatch.

**Mapping to start with (matches Crucible's 4.41 bpw path).**

| Projection | Bits |
| --- | ---: |
| GDP input (`wq/wk/wv/wo_gate` concatenated) | Q4 G32 |
| GDP decay/beta logits, router gate, indexer | Q8 G64 |
| GDP output (`wo`), DSA q/k/v/o | Q6 G32 |
| Dense FFN, shared FFN, routed-down | Q5 G32 |
| Routed-up / latent projections | test Q5 vs Q8 |
| LM head first 65,536 rows | Q8 G64 |
| LM head remaining rows | Q6 G32 (or 2-stage head, P0-2) |
| MTP projections | Q4 G32 |

**Implementation steps.**

1. Add deterministic, torch-free packer functions for G32 Q4/Q5/Q6
   (least-squares scale fit, split high-bit plane) and G64 Q8 (per-64 scale).
   Unit-test round-trip dequantization against float64.
2. Add packed format metadata per projection and a load-time mapping table.
   Router gate is currently BF16 in `_w8_trunk_key`; moving it to Q8 G64 is part
   of this table. Keep BF16 `strict` and W8 fallback registered until the model
   gate passes. Parallelize/stream packing so load time does not regress beyond
   the current ~2.7 s W8 quantization budget; measure cold/warm load.
3. Extend `NemochonkDeviceWeights` to allocate/upload packed weights and
   expose lookup. Dispatch on geometry/quant, not model identity.
4. Add decode GEMV kernels: `Rows=1..16` plus batched 32 specialization,
   aligned 64-bit code loads, register LUT decode (E2M1/perm for MXFP4;
   Q4/Q5/Q6/Q8 unpack), group scale applied once per 32 values, fixed split-K
   reduction order so row counts stay bitwise equal, cold streaming hints for
   one-shot weights, packed scale quads as a later step.
5. **First bounded slice:** pack `gdp_in_proj` (Q4 G32) and the MTP
   projections (Q4 G32), route decode, run operator gate + AR/MTP A/B. Then
   extend the projection table one class at a time.
6. Keep native MXFP4 expert codes; packed UE8M0 scale planes are P2.

**Kernel techniques to copy.** 16-row template specialization and 32-row
batched decode; E2M1/perm LUT decode; aligned 64-bit loads; group scale once
per 32 weights; fixed reduction order across row counts; cold cache hints;
packed scale quads; prefill panel layout (32-row panels, K=4096 strip transpose,
striped W2), 128-row WMMA panels with double-buffered LDS, weight decode into
WMMA fragments, activation LUT for clamped-ReLU², and packed BF16 activation
output from W1 for W2 (the prefill half lands in P1-1).

**Validation / acceptance.**

- Operator gate against float64 dequantized reference for every new packed
  kernel, including 1/7/33/4096 rows, tile boundary ±1, ragged tails, finite
  outputs, max-abs reported, strict fallback registered.
- Bitwise parity of row-specialized decode across row counts; same-schedule
  determinism; AR/MTP token parity within the candidate.
- Same-host `nemochonk_bench.py` A/B: AR decode and MTP decode improve; profile
  shows the expected weight-traffic drop.
- Model-quality gate on the promotion candidate: ΔNLL limits, retrieval, task
  battery, three repeats deterministic/finite. Crucible's author-reported KLD
  0.011 nats is against its own exact path, not hipEngine's BF16 strict;
  re-measure on hipEngine.
- Confirm the default route through `LLM.generate()`/`hipengine serve`; record
  the sweep in `benchmarks/experiments/` and a worklog entry for handoffs.

**Risks.** Quant quality on hipEngine's gate; reduction-order changes breaking
bitwise AR/MTP parity unless one contraction order is kept per row; startup
packing time; memory footprint; keeping `strict` BF16 unchanged.

### P0-2. Reduce vocabulary-head traffic: two-stage/low-rank draft head, then exact target screen

**Status:** open. **Depends on:** P0-1 is not a hard dependency, but P0-2 is the
next-largest decode lever after it.

**Current state.** hipEngine already has an exact greedy target screen:
per-row signed Q8 coarse table + residual radius, then exact BF16 rescore of
survivors (`acc186435`; `_lm_head_screen_argmax`, `nemochonk_screen_pack_kernel`).
Rows 1-8 and zero-hidden ties match the full BF16 head bitwise; rows above 8
fall back to full logits. The MTP draft head is a separate full-vocab W8 copy
(`ensure_w8_lm_head`, `enable_w8_lm_head`, `argmax_logits`), ~805 MB per draft
step. So this item has two distinct slices; do not replace the target screen
with an unproven shortlist.

**Adopt.** faf's Act-PCA two-stage pipeline (`runtime/act_pca.cpp`,
`kernels/draft2s.hip`) and/or Crucible's Q4 banded draft head + exact Q4 target
screen with a proven bound. Prefer Crucible's exact bound for target
verification; keep faf-style PCA shortlists for the draft head first.

**Owner files.** `hipengine/runtime/nemochonk_device.py`
(`_lm_head_screen_argmax`, `ensure_w8_lm_head`, `enable_w8_lm_head`,
`argmax_logits`, MTP runner draft/verify); `hipengine/kernels/hip_gfx1151/nemochonk.hip`
+ `.py` (screen/argmax/draft kernels); `hipengine/generation/nemochonk.py`
(MTP draft/verify loop); a calibration cache under
`~/.cache/hipengine/nemochonk/` (add an env var to `docs/ENVS.md` only if an
explicit override is needed); tests.

**Implementation steps.**

1. Instrument draft-step ms and target-screen/verify-head ms in the bench
   profile so the share of each slice is measured before editing.
2. **P0-2a draft head first.** Replace the full 262,144-row W8 argmax with
   either:
   - Crucible-style banded draft: Q4 head for the first 16,384 IDs plus one
     candidate per remaining 32-ID band ranked by the previous committed row,
     then target-score the selected ID (~24k rows/step); or
   - faf-style Act-PCA: calibrate an orthonormal `R=512` basis from ~1,000 real
     BF16 hidden states on first load (FP64 dual-Gram eigensystem), cache it
     (~2.6 MB), project `x_r = x·E^T`, score a Q4 G64 preview, shortlist
     `M_cand=512` with cap 1024, and run exact Q8 gather dots on the shortlist.
   Cache the calibration keyed by checkpoint/quant/config; a missing or stale
   basis triggers calibration, not refusal. Draft candidates are always
   verified by the target, so this slice is lossless; measure draft-step ms,
   acceptance and MTP tok/s.
3. **P0-2b target head second.** Reduce the exact target screen bytes while
   preserving exact greedy winner parity. Start with Crucible's Q4 coarse table
   (262,144×3072 Q4 ≈ 402 MB vs ~805 MB Q8) + Cauchy-Schwarz/rounding bound +
   exact BF16 rescore. Q4 halves the coarse table but increases the residual
   radius and survivor rescore traffic; measure both before promoting.
   Alternatively evaluate a PCA shortlist for verify only if it has an exact
   fallback and a measured zero-mismatch record on held-out prompts; do not
   make target verification approximate by default.
4. Preserve fallback behavior for grammars, `logit_bias`, `top_k=0`,
   `top_k>20`, FP32 and any unsupported sampling path. Keep `strict` on the
   full BF16 head. Add tests for exact winner values/argmax, ties, row-count
   boundaries, fallback triggers and cache invalidation.
5. Re-run depth 1/2/3 sweeps and `nemochonk_mtp_serving_evidence.py` after the
   draft head lands; then decide whether depth >3 (P0-3) is worth re-opening.

**Landed 2026-12-21.** Coarse screen uses 128-thread blocks (hidden=3072
runs three full vector passes, no scalar tail) and rescore uses 1024 threads:
coarse rows1 4.52→3.54 ms, rows4 5.04→3.58 ms, rescore 0.38→0.15 ms; AR
41.4→43.92 tok/s, MTP3 55.1→57.53 tok/s, token parity preserved. A Q4 coarse
table with Cauchy bound was simulated on real lm_head rows: single-scale Q4
left 248,420/262,144 survivors and Q4 G32 left 92,973 (Q8 leaves 4-10), so
exact rescore traffic dominates; rejected for speed. Q8_G64 head and a
different exact shortlist mechanism remain.

**Expected impact.** Draft step traffic ~805 MB → ~40–75 MB (~11x); target
screen ~805 MB → ~402 MB (Q4) or ~74 MB (PCA verify shortlist). faf reports
2.2–2.7 ms saved per verify round and 30–44% draft-step latency cut on Qwen
(author-reported); on hipEngine the draft step is a larger share, so the win
should be larger. Treat these as author-reported/projection until measured.

**Validation / acceptance.** Operator gate for new kernels; exact target
winner parity on greedy rows and ties; fallback tests; quality gate at
promotion; MTP lossless parity (greedy/sampled, AR vs MTP); same-host A/B of
draft-step ms, verify-round ms and MTP tok/s; route confirmation.

**Risks.** Calibration portability/staleness (cache keyed by checkpoint/quant;
recompute when stale); shortlist approximation risk on target verify (use exact
bound or measured fallback); memory/load time; preserving top-k/sampling
semantics.

### P0-3. Rework MTP policy, add suffix/lookup drafts and tree verification

**Status:** partial. Suffix lookup drafting, line-number-stripped view, and
per-position acceptance-model draft-length selection landed default-on
(`hipengine/generation/nemochonk_suffix.py`); calibrated startup cost gate,
tree verification, and multi-slot admission evidence remain. **Depends on:**
P0-2 draft head for the cost assumptions; suffix drafts can start earlier
because they do not require a cheaper head.

**Adopt.** faf's calibrated cost gating and escalating margin, suffix drafting
and line-number-stripping lookup view; Crucible's lookup index and 2-branch
tree.

**Owner files.** `hipengine/generation/nemochonk.py` (`_AdaptiveMTPDepth`,
resident draft/verify loop, `speculative_desired_candidate_count`,
`register_speculative_request`); `hipengine/runtime/nemochonk_device.py`
(MTP runner, rollback, draft/verify batches); `hipengine/models/nemochonk.py`
(`speculative_mtp_serving_implementations`, capability declaration); attention
and indexer kernels for tree masks; new suffix-index module near the generator;
scripts `nemochonk_bench.py` and `nemochonk_mtp_serving_evidence.py`.

**Implementation steps.**

1. **Lossless suffix/lookup drafting first.** Add a per-slot LZ77-style hash
   chain over prompt + generated history; a suffix match agrees with the MTP
   head's first draft, then replaces the chain with the copied continuation.
   Choose draft length with a per-position acceptance model maximizing expected
   emitted tokens per verify ms. Include a line-number-stripped view for tool
   output. Start with faf defaults (`suffix-draft-max=10`, `suffix-min-match=4`)
   and compare with Crucible's min 8 IDs / max match 32 / per-request cap.
   Drafts are verified by the target, so output must remain token-identical to
   AR under the same arithmetic.
2. **Calibrated cost gate.** Measure draft-step and verify-row latency grids on
   the actual GPU at startup (or from a persisted calibration cache); compare
   expected emitted tokens per ms against the verify cost curve; use margin 1.5
   + 0.08/step for greedy and a sampled cost gate. Keep the existing width-4-7
   target-only AR fallback and per-row depth-1 lock.
3. **Multi-slot row budget.** Cap per-slot depth by the verification-row
   workspace: currently `MAX_LOGIT_ROWS = 32` (the model plugin also declares
   `max_group_rows=8` for serving admission), so
   `depth <= min(checkpoint_depth, MAX_LOGIT_ROWS // n - 1)`; the width-8
   adaptive policy additionally caps depth at 1. Expand only with serving
   evidence. Share draft/verify weight passes across slots and use per-row cost
   gating or AR fallback for rows below the acceptance floor.
4. **Depth >3.** Current code clamps to `mtp.depth=3`; the 2026-12-19 depth 4/5
   probe was rejected for token mismatch and speed. Do not enable deeper chains
   until the mismatch is fixed and P0-2 makes draft/verify cheap; then re-run
   with token parity.
5. **Tree speculation.** After suffix/cost work, add a 2-branch leaf at the root
   and first proposal for single-slot vendor sampling (up to 7–8 target rows).
   Requires tree-mask handling in sparse MQA/indexer (sibling exclusion, dense
   ancestor packing) and branch rollback. GDP snapshots and `KVLiveSpans`
   copy-on-write already exist; verify target selects the surviving leaf.
6. **Revisit automatic admission.** After the draft head and cost gate, rerun
   `scripts/nemochonk_mtp_serving_evidence.py --capacity 8 --decode-tokens 32`
   (all-accepted and distinct prompts). If widths 1-8 beat AR on both, update
   the model plugin's `automatic_eligible` and candidate depth; otherwise
   record the exact winning cell and keep explicit-only.

**Landed 2026-12-21.** Per-slot suffix hash chain proposes a continuation
when it agrees with the MTP head's first draft; long matches (>=8 tokens) may
extend the verify batch up to 7 drafts, with per-position Beta-smoothed
acceptance choosing the length. A line-number-stripped lookup view handles
numbered tool output. Measured on NemoChonk-Nano-95B-A7B-Preview gfx1151,
128-token repeated-pattern prompt, depth 3: lookup 93.9 tok/s vs no-lookup
73.2 tok/s (+28%), both token-identical to AR; default short prompt unchanged.

**Expected impact.** Removes the ~5 ms/draft-step cost after P0-2, raises
accepted tokens per target pass, and adds suffix-draft gains on code/edit/tool
workloads. faf reports +7.1% geomean agentic on Qwen4, +3.9% on Flash-Next and
up to +28% on rewrite/refactor turns; Crucible reports copy workloads reaching
155.9 tok/s with lookup (all author-reported). Treat as directional until
measured on NemoChonk.

**Validation / acceptance.** MTP losslessness: greedy/sampled token parity,
tree vs serial, rollback/replay, prefix-reuse parity, `strict` unchanged.
Suffix lookup: exact output parity with AR, line-number view tests, min-match
boundaries. Cost gate: calibration determinism, per-row fallback, width 1-8
serving evidence. Quality gate at promotion; route confirmation.

**Risks.** Tree-mask and rollback complexity; suffix lookup cost on low-match
workloads; calibration drift; multi-slot scheduling and depth grouping; prompt-
conditioned policy is forbidden (suffix lookup is content-based but verified,
not a model-identity or fixture gate).

### P0-4. Replace sequential GDP prefill with chunked WY/UT WMMA or a fused scan

**Status:** partial. **Depends on:** Phase 0 profile of GDP share. A scalar
8-token chunked WY/UT prototype was validated (rel L2 3.6e-9) but measured
56.5 ms/layer vs 17.3 ms/layer for rowsplit due to extra M/P dot work and LDS
traffic; deleted 2026-12-21. LANES=4 rowsplit was also rejected (23.1 vs
17.3 ms/layer at 16K). A faf-derived 8-wave BT=10 WMMA WY/UT port measured
18.1 ms/layer with half-u (slower than rowsplit) and 15.3 ms/layer with
single-half U but exceeded the state-accuracy gate (rel 8.4e-4); rejected.
Remaining paths are a faster fused scan or a reworked WY/UT schedule.

**Adopt.** faf's `gdp_wy_wmma_prefill` (BT=10, 510-token strips sized for the
32 MiB MALL, `half-u` F16 hi+lo on U/PU/K^T U) and/or Crucible's
register-resident `FusedScan` (512 threads/head, 8-token tiles, fused
conv/decay/beta/L2/gated RMSNorm).

**Owner files.** `hipengine/kernels/hip_gfx1151/nemochonk.hip` + `.py`
(`nemochonk_gdp_recurrence_prefill_bf16_kernel`,
`nemochonk_gdp_recurrence_prefill_rowsplit_bf16_kernel`, launchers);
`hipengine/runtime/nemochonk_device.py` (GDP prefill path and fused glue);
`hipengine/runtime/nemochonk_reference.py` (oracle); tests.

**Implementation steps.**

1. Profile the GDP prefill stage at 512 and 4096 tokens to quantify its share
   before editing. The 2026-12-18 rowsplit change already parallelized value
   rows and added a four-token LDS window; the remaining serial dimension is
   the token loop and per-token block syncs.
2. Choose one mechanism first: chunked WY/UT WMMA (faf) for matrix-unit
   throughput, or a register-resident fused scan (Crucible) for lower launch
   and global-memory overhead. Keep the current recurrence as the `strict`
   fallback and register it under the production kernel's primitive.
3. Keep the same BF16 activation boundaries as the model contract; keep the
   exact/current path for `strict`. Fuse conv1d+SiLU, decay/beta, L2 norm,
   recurrence and gated RMSNorm where they are still separate, and size strips
   so intermediate qkv/beta/g buffers fit in the 32 MiB MALL.
4. Validate against the float64 reference and existing GDP reference tests
   (including the 3-Householder case, snapshots, 64/65/127 tokens, ragged
   lengths). Measure prefill at 512/1K/4K/16K/32K and run long-context
   qualification.

**Expected impact.** GDP is 32 of 40 blocks and currently serial per token;
faf reports 1.62x (`half-u`) / 1.83x (`half`) over its exact scan
(author-reported). This is likely the largest single prefill win after packed
weights.

**Validation / acceptance.** Operator gate against float64 reference within the
declared class; GDP reference tests; bitwise/statistical parity as declared
(cross-profile differences are diagnostics); same-host prefill A/B; long-context
qualification; quality gate at promotion; strict unchanged.

**Risks.** Chunked WY/UT numerical stability and activation boundaries; MALL
strip sizing; snapshot/tree support in the new kernel; keeping the strict
fallback registered and fast enough for bisection.

### P0-5. Overhaul MXFP4 MoE prefill kernels

**Status:** partial. Panel W1/W2 BN384 block384 kernels, activation LUT, W2
strip-major repack and W1/W2 combined panel launches landed; current 4096
prefill panel MoE is ~501 ms. 2026-12-21: moved W1 to a 128-thread/128-column
single-stage 16 KiB LDS panel (W2 remains 384-thread double-buffered; 128-thread
W2 was slower): local W1 microbench 10.65 -> 10.05 ms at 4096 routes and
34.82 -> 32.58 ms at 16K; real prefill median-of-3 512/4096/16384
1725.6/2399.4/2408.0 -> 1768.2/2430.2/2426.6 tok/s. XOR-swizzled tiles,
tile-shape selection, pre-gather, scale planes and further gather work remain.
**Depends on:** P0-4 or independent; profile first.

**Adopt.** faf's specialized XOR-swizzled WMMA tiles + Crucible's packed panel
experts.

**Owner files.** `hipengine/kernels/hip_gfx1151/nemochonk.hip` + `.py`
(`nemochonk_sorted_mxfp4_wmma_kernel`, grouped paths, route/workspace code);
`hipengine/runtime/nemochonk_device.py` (route grouping, workspace, grouped and
sorted MoE dispatch); tests.

**Implementation steps.**

1. Profile sorted and grouped MoE stages at 4096 tokens and record the
   rows-per-expert histogram. The current sorted kernel is 128 threads, BN=128,
   BK=32/64, 16-row tiles up to 64 rows, decoding MXFP4 into BF16 LDS every K
   block with no double-buffering, XOR swizzle, tile-shape selection,
   pre-gather, or fused combine/norm.
2. Route grouping once for W1/W2; pre-gather x into grouped slots.
3. Add tile shapes selected by rows-per-expert (`64x64 2x2`, `128x64 1ts/4ts`,
   `128x128 bk32/bk64`; 256 threads, 16–32 KiB LDS). Add XOR-swizzled LDS for
   zero bank conflicts; preserve 0-ULP parity with the simple kernel where the
   contraction order is unchanged (dedup/M=1), and treat cross-tile differences
   as diagnostics that must pass the operator gate. Software pipeline the K
   loop; stage unscaled BF16-decoded codes in LDS and apply the block scale to
   the FP32 accumulator, or decode scaled BF16 values; test both paths.
4. Fuse combine + expert RMSNorm; use the activation LUT for clamped-ReLU²;
   keep W1's packed BF16 activation layout as W2's input (Crucible
   `PanelExperts`/`StoreActivated`); keep a dedup path for 2–16 tokens so
   repeated experts are read once and `T=1` on the decode path.
5. Do not repeat the closed experiments unchanged: coalesced two-thread-per-row
   staging, K-tile raw prefetch, grouped accum staging for 2 rows, and four
   output rows per warp were all rejected for speed. If revisiting, state the
   changed mechanism and re-run the profile.

**Expected impact.** MoE prefill is ~36% of the 4096-token profile; tile,
bandwidth and occupancy gains of 1.5–2.5x on this stage are plausible
(projection, not measured).

**Validation / acceptance.** Operator gate against float64 dequantized
reference (1/7/33/4096 rows, tile boundary ±1, ragged tails); reference tests at
64/65/127 tokens; bitwise dedup/M=1 parity; AR/MTP token parity; same-host
profile of sorted/grouped MoE ms and total prefill; quality gate at promotion.

**Risks.** LDS bank conflicts and occupancy; register spills; exact reduction
order; route grouping overhead at small T; preserving the strict fallback.

### P1-1. Packed-weight dense prefill and larger solo chunks

**Status:** partial. Packed G32 expand/WMMA tile products, double-buffered
packed tile products, rows_tile=128, and single-request chunk 16384 landed.
**Depends on:** P0-1 packed formats.

- Use the P0-1 packed formats in WMMA prefill panels (128/256-row tiles,
  double-buffered LDS stages, register fragment decode), and fuse gate/up +
  SwiGLU and output/input transforms like faf's `linear_ht4_wmma_swiglu_kernel`
  and Crucible's `ProjectWide`/`ProjectPair`.
- Raise the solo prefill chunk from 2048 toward 4096–8192 **only after measuring
  NemoChonk workspace memory, prefill tok/s, and decode ITL**. Split unaligned
  chunks into aligned 512-row bulk + tail (Crucible). Keep 512-row chunks with
  the existing scheduler policies when another slot is decoding; DRR/prefill-
  yield is evaluated in P1-4. Note the 2026-12-20 Qwen4 row where capping at
  2048 beat 4096: do not generalize chunk policy across models.
- **Owner files:** `hipengine/kernels/hip_gfx1151/nemochonk.hip` + `.py`;
  `hipengine/runtime/nemochonk_device.py` (`MAX_PREFILL_TOKENS`, workspace);
  `hipengine/generation/nemochonk.py`
  (`single_request_max_prefill_chunk_tokens`, `engine_loop_config_defaults`).
- **Acceptance:** prefill 512/1K/4K/16K/32K; capacity 1/4/8 prefill+decode;
  workspace memory; root-logit/chunk equivalence checks where applicable;
  operator gate; quality gate; route confirmation. Expected: fewer full weight
  passes for 4K prompts, higher expert row density, fewer activation/wide
  residual launches.

### P1-2. Decode kernel fusion and streaming schedule

**Status:** open. **Depends on:** P0-1 for packed decode; can start with
independent fusion on the W8 path.

- Fuse independent projections sharing an input into one grid (Crucible
  `InputProjections`: GDP QKV/gate + decay/beta + indexer + shortcut down + next
  gate).
- Fuse wide residual read/write with MX input prep (`WideMx`), fuse routed W1 +
  shared W1 (`ProjectExperts`), fuse shared/routed W2 + next wide write
  (`ProjectWide`/`ProjectPair`).
- Eliminate `_copy_rows` q/k/v launches by writing projections into consumer
  layouts; fuse RMSNorm/activation/wide-residual glue.
- Add cold streaming hints (`slc`/`dlc`/`kCold`) for one-shot weights, channel
  staggering of weight rows, and optional lookahead prefetch on a second stream
  into the 32 MiB MALL. Crucible reports 1.15–1.21x on a layer-sized chain and
  no gain at ≥4 MiB chunks (author-reported); measure NemoChonk's chain.
- Merge duplicate expert IDs across rows in batched decode (Crucible
  `ExpertBody` ballot merge; faf dedup) and share one route permutation across
  slots.
- **Owner files:** `hipengine/runtime/nemochonk_device.py` (forward paths,
  `_copy_rows`, projection dispatch); `hipengine/kernels/hip_gfx1151/nemochonk.hip`
  + `.py`; `hipengine/kernels/hip_gfx1100/quant/w8a16_linear.*` if the W8
  fusion is shared.
- **Acceptance:** decode event sum and AR/MTP tok/s; operator gates; bitwise
  row parity for rowtile; quality gate; route confirmation. The 2026-12-18
  profile shows host dispatch is not the bottleneck; target memory traffic and
  wave utilization.

### P1-3. Attention/indexer prefill and long-context upgrades

**Status:** partial. **Depends on:** none. Panel index scoring (exact int8 WMMA
via balanced base-64 digits, 16384-key windows, 4x128 geometry fallback),
radix top-k, prefix-chunk skipping, and a combined MoE W1/W2 panel launch
landed 2026-12-21: 16K prefill 1596 -> 2111 tok/s, indexer score 1454 -> 169 ms,
top-k 805 -> 70 ms, sparse WMMA attention 808 -> 542 ms with pre-decoded FP8 KV
scratch, single-request chunk 16384 (workspace 6.86 GiB). Bc=128 register-K
WMMA attention remains. 2026-12-21: padded the WMMA partial-score exchange to
a 12-float lane stride with float4 loads/stores, reduced router top-k to
warp-0 register selection (1.25 -> 1.13 ms/layer prefill), and hoisted the
constant Q WMMA fragments out of the sparse attention batch loop (attention
microbench 6.66 -> 6.16 ms/layer); combined prefill 4K/16K improved
2361.2 -> 2393.8 / 2342.0 -> 2377.0 tok/s. 2026-12-21: adapted faf's Bc=128
register-K WMMA v2 sparse attention (FP16 operands matching the decoded FP8
cache, padded Q/P LDS strides to remove bank conflicts); local sparse attention
microbench (16384 tokens, topk 2048, 16 heads x 256 dim, gfx1151) median
56.66 -> 45.56 ms, and full `tests/test_gpu_nemochonk.py` passed. Real-checkpoint
prefill single run 4096/16384 = 2392/2485 tok/s; chunk equivalence at
2048/4096/8184 passed (`--check chunk`).

- Adopt faf's Bc=128 register-K WMMA v2 prefill (zero K LDS, direct register K
  with prefetch, streaming index loads, ≤24 KiB LDS, 2 workgroups/CU) and
  Crucible's panel index scoring (WMMA-emulated exact FP8 dots via balanced
  base-64 digits, 16K-key windows sized for the MALL, split-K MQA + merge,
  radix top-k).
- Pack KV + index keys in one row/page layout for locality (Crucible 528 B KV +
  132 B index; 64-token pages). Keep hipEngine's checkpoint FP8 semantics;
  faf's KV8 asymmetric scales are an alternative only if KV precision needs
  change, since hipEngine already matches the checkpoint's FP8 group-128 format.
- **Owner files:** `hipengine/kernels/hip_gfx1151/nemochonk.hip` + `.py`;
  `hipengine/runtime/nemochonk_device.py` (paged/flat MQA/indexer, KV layout).
- **Acceptance:** operator gates; sparse-boundary reference tests (shuffled
  paged KV, non-zero prefix, non-multiple-of-16 top-k, `-1` padding, all-masked
  row); long-context qualification at 2048/4096/8180/32K; attention stage ms;
  quality gate at promotion.

### P1-4. Serving/cache and concurrency improvements

**Status:** open. **Depends on:** P0-3 suffix index for the shared lookup work.

- Add a suffix index per slot (shared with P0-3) and a calibrated MTP profile
  cache.
- Consider a RAM hot-snapshot tier + NVMe `O_DIRECT` delta checkpoints like
  faf's prompt cache (hipEngine currently has paged KV + 512-token radix
  entries); at minimum add a persistent disk tier and memory governor, with
  explicit byte accounting and free-space floors.
- Evaluate DRR prefill arbitration with `chunk-shared`/`prefill-yield` and
  Crucible's near-done decoder extra steps (≤32 steps or 750 ms) on top of the
  existing `protect_decode`/`protect_ttft`/`fair`/`token_budget` policies. Do
  not replace a working scheduler policy without same-host A/B evidence.
- Keep prefix-reuse accounting and COW paged KV; add the prompt-vs-decode
  reduction split / tail recompute boundary (≤512 tokens) for multi-slot
  sessions if measured beneficial.
- **Owner files:** `hipengine/generation/nemochonk.py`,
  `hipengine/generation/engine_loop.py`, `hipengine/runtime/nemochonk_device.py`,
  new cache module, scripts `nemochonk_prefill_batch_bench.py`,
  `nemochonk_mtp_serving_evidence.py`, `nemochonk_long_context_qualify.py`.
- **Acceptance:** prefill batch bench; width 1-8 MTP serving evidence; long-
  context qualification (chunk equivalence, KV pressure, prefix TTL); HTTP
  tests; exact ownership and memory accounting; quality gate for promoted
  routes.

### P2. Smaller/hardening items

- **Packed MXFP4 scale planes** (base exponent + 2-bit deltas with escape) for
  ~6% less expert traffic and fewer scale loads. After P0-5; validate escape
  handling and 0-ULP parity.
- **Lossless Huffman-in-LDS BF16 path** for the `strict` head/projections
  (optional memory-traffic win; high implementation cost). Keep it off the
  production critical path; measure strict-path load/traffic separately.
- **Exactness/parity test matrix** for every new kernel: row counts 1..16/32,
  ragged/unaligned shapes, strict vs packed, AR vs MTP token parity, rollback,
  chunk sizes, and fallback triggers. Add the new kernel's arithmetic owner to
  the test list.
- **Keep the `strict` BF16 profile and a `CRUCIBLE_EXACT`-style oracle** for
  bisection and quality gates; default to packed production only after the
  model-quality gate passes.

## 7. Implementation sequence and checkpoints

### Phase 0 — Freeze the baseline and clear gate debt

1. Record the starting commit, host/ROCm/clock state, checkpoint snapshot and
   model path. Run the canonical `nemochonk_bench.py`, `nemochonk_quality_gate.py`,
   `nemochonk_mtp_serving_evidence.py`, and `nemochonk_long_context_qualify.py`
   on current `main`; save artifacts under `benchmarks/results/`.
2. Run the model-quality gate on the current default production path to clear
   the "production gate pending" rows from 2026-12-18/19. If a current default
   route fails, record the failing artifact and command that clears it; do not
   silently downgrade.
3. Confirm the default route through `LLM.generate()`/`hipengine serve` and
   record the selected variant/fallback reason.

Exit: baseline artifacts and gate state are recorded; the next item has a
measured share of the gap.

### Phase 1 — P0-1 packed trunk (decode first)

Pack `gdp_in_proj` + MTP projections, operator gate, AR/MTP A/B, then extend
the projection table. Do not mix prefill WMMA changes into this phase. Exit:
decode gain survives the full path, quality gate passes for promotion, strict
unchanged.

### Phase 2 — P0-2 heads

Land P0-2a draft head, measure draft-step ms and MTP tok/s, then P0-2b target
screen with exact parity. Re-run depth sweeps and serving evidence. Exit:
draft-step cost and target-head traffic reduced with exact target winner parity.

### Phase 3 — P0-3 MTP policy

Suffix lookup + cost gate, then tree masks/rollback, then auto-admission
evidence. Exit: lossless MTP parity across all paths and a recorded
width-1-8 serving result.

### Phase 4 — P0-4 GDP, P0-5 MoE, P1-1 packed dense prefill/chunks

Profile before each change; keep one mechanism per iteration. Exit: prefill
512/1K/4K/16K/32K improves, workspace and concurrency ITL stay within budget,
quality gate passes for promoted routes.

### Phase 5 — P1-2 decode fusion, P1-3 attention/indexer, P1-4 serving

Close the remaining decode/prefill/serving gaps. After P0-2/P0-3 and again
after Phase 4, run a same-host Crucible/faf/hipEngine comparison on the same
prompts and context once the engine-specific packs are available; record pack
identity, commands and protocol. Until then, keep external rates labeled
author-reported.

**Every phase:** update the status board, add one `benchmarks/experiments/`
file per concluded sweep, run the applicable tests, and write a worklog entry for any
decision, blocker or handoff.

## 8. Validation and non-goals

- **Quality gate:** any packed default must pass hipEngine's operator gate
  (kernel vs float64 reference within precision class), gold-text NLL, long
  retrieval and the task battery. Output identity is required only for
  `strict`/exact comparisons; KL/top-1 are diagnostics for packed variants.
- **MTP losslessness:** greedy/sampled token parity, tree paths vs serial
  decode, rollback/replay parity, prefix-reuse parity, and `strict` unchanged.
- **Do not copy blindly:** faf's uncensor preset, Qwen-specific PLE/n-gram
  machinery, or different model families' kernels are out of scope for
  NemoChonk. Crucible's author-reported KLD/top-1 is against its own exact
  path, not hipEngine's BF16 strict; re-measure on hipEngine.
- **Author-reported vs measured:** every external rate in this note is
  author-reported; no same-host cross-engine comparison exists yet, and the
  engine-specific weight packs are not downloaded. The next step after
  implementation should be a same-host Crucible/faf/hipEngine run on the same
  prompts and context, since both engine repos are local and the original
  checkpoint is available.
- **Non-goals:** no model-identity gates, no prompt/token-conditioned policy,
  no silent downgrade, no default-off production flags, and no published
  benchmark number without the evidence required by
  [`BENCHMARK.md`](../BENCHMARK.md).

## 9. Closure criteria

The campaign is complete when:

- every P0 item is either landed with a same-host A/B, operator gate,
  model-quality gate (for promotion), default-route confirmation and recorded
  evidence, or rejected with a record in `benchmarks/experiments/` and deleted
  code;
- the `production` path passes the model-quality gate on the pinned checkpoint;
- a same-host comparison against Crucible and faf (once their packs are
  available) shows the gap is closed or the remaining gap is attributed to named
  measured walls;
- the model card, benchmark rollup, experiment files and this campaign status
  reflect the final state.

## 10. Source map

- **Crucible:** `~/crucible-strix-halo/docs/NEMOCHONK_DESIGN.md`,
  `docs/how-it-got-fast.md`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`,
  `engine/model/nemochonk/{weights.h,decode_forward.h,batch_forward.h,gpu_forward.h,fused_decode.h}`,
  `engine/model/nemochonk/kernels/{g32.h,g64.h,decode.h,prefill.h,tiled.h,panel.h,gdp.h,dsa.h,head_screen.h,huffman.h,huffman_device.h}`,
  `engine/runtime/batch_forward.h`, `engine/serve/batched_serve.h`.
- **faf:** `~/faf/docs/{WEIGHTS_MISTRAL5_NANO.md,CONFIGURATION.md,BENCHMARKS.md}`,
  `deploy/faf-server.mistral5-nano.conf`, `runtime/mistral5.{cpp,hpp}`,
  `runtime/act_pca.cpp`,
  `kernels/{linear_ht4.hip,ht4_device.hpp,wmma_gemm.hpp,moe_mxfp4.hip,gdp.hpp,attention_mqa.hip,dsa_indexer.hip,kv8.hip,draft2s.hip,linear_q8.hip}`,
  `serve/{engine.cpp,mtp_calib.cpp,suffix_draft.hpp,memory_plan.cpp}`.
- **hipEngine:** [`MODEL-NEMOCHONK.md`](../model-cards/MODEL-NEMOCHONK.md),
  [`benchmarks/README.md`](../../benchmarks/README.md),
  [`benchmarks/results/2026-12-20-gfx1151-release/`](../../benchmarks/results/2026-12-20-gfx1151-release/),
  [`benchmarks/EXPERIMENTS.md`](../../benchmarks/EXPERIMENTS.md),
  `hipengine/runtime/nemochonk_device.py`,
  `hipengine/kernels/hip_gfx1151/nemochonk.hip`,
  `hipengine/generation/nemochonk.py`, `hipengine/models/nemochonk.py`,
  `hipengine/loading/nemochonk.py`,
  `hipengine/kernels/hip_gfx1100/quant/w8a16_linear.{hip,py}`.
