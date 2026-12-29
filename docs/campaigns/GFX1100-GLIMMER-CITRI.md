---
status: current
owns: gfx1100 Muse Glimmer 1.5 Citri comparison, experiment sequence and acceptance criteria.
---
# gfx1100 Glimmer 1.5: Citri optimization campaign

Opened 2026-12-29 against hipEngine `8999d5705c`. **Reduce the cost of a target pass and increase the number of useful tokens it commits.** Start with a lossless compact Q4_K representation and an eight-row proposal tree. Both can be tested before changing activation precision. The larger bet is a dedicated sixteen-row integer matrix verifier that reads the weights once. Keep the original path for general Q4_K.

The goal is to match or beat the best engine on the **same device, model files, workload and quality bar**. Citri is the primary comparator, Enigma the same-weight reference and the llama.cpp forks sources of HIP techniques. These are research notes, not release benchmark rows. The RX 7900 XTX failed firmware resume even after targeted recovery; use the isolated W7900 until the XTX is operational. Do not convert W7900 results into XTX claims.

## What the evidence says

Rates below are tokens/s. Dashes mean no result used. The rows **do not** form a head-to-head ranking.

| Engine and device | Prefill | Ordinary decode | DFlash2 decode | Scope |
|---|---:|---:|---:|---|
| hipEngine W7900, f0cb55f79d | 1,205 | 35.93 | 65.24 | Ordinary release run; speculative aggregate from paired run |
| hipEngine W7900, 8999d5705c | — | — | 71.64 | Same paired run, not a fresh ordinary benchmark |
| [llama.cpp Vulkan on XTX](https://github.com/David2024patton/itak-torch-rebuild/blob/main/docs/research/2026-10-26-glimmer-7900xtx-benchmarks.md) | 760 | 44.07 | — | Q4_K_M pp512/tg128; not a confirmed matching 1.5 revision |
| Enigma HIP XTX | 758 | — | 63 prose / 114 code | Q8_0 KV, different cache state |
| Citri XTX English | 1,510 | 51.22 | 147.0 ± 8.0 | Meta INT4, sampled Strata |
| Citri XTX Python | 1,479 | 51.18 | 172.1 ± 14.5 | Meta INT4, sampled Strata |
| Enigma Citri XTX | 1,313 | — | 139 prose / 262 code | Unsloth, short greedy answers, prefill at 30K |
| [llama.cpp TP2](https://github.com/ushotmireal/muse-glimmer-rdna3/tree/eccf63f7e169ee141e46102b9c9cd04de5737e33) | 1,329 | — | 46.95 Korean / 130.37 C++ | **Two** XTXs, 31,744 + 512, two runs; prose diverged |

No verified external W7900 match found. Gufo's gfx1150/1151 reports are not discrete RDNA3 controls. The earlier Gufo-inspired prefill tile lost at both 512 and 1,024 rows; do not rerun it unchanged.

### Local baseline

[Previous paired study](../../worklog/entries/20261229T075806.255487Z-lhl-glimmer-w7900-40a352.md): epyc W7900, TheRock 10.2, `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` and `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `LLM.generate_speculative_detailed`, greedy 512+129, prefix cache off. Four categories × three alternating repeats, separate verification graphs. Total wall 29.875 → 27.800 s; all candidate IDs matched ordinary greedy. Code 63.38 → 64.58, English 56.74 → 67.09, Japanese 59.43 → 59.26, mixed JA/EN 90.30 → 116.52 (category medians). Do not substitute the mixed result for prose.

The original session's `combined4.jsonl` had 444 target decode forwards over 12 optimized requests: 3.46 transitions/forward and 48.29 ms/forward including draft and host work. These are not isolated projection timings. `8c23683d8e` paired waves and packed loads; `8999d5705c` widens four proposals to seven after two fully accepted blocks and resets on a miss. Explicit fixed depth stays fixed. Depth alone cut held-out wall by 1.54%. Earlier W7900 traces at seven vs fifteen proposals on one code prompt: 36 vs 34 cycles but 16,272 vs 30,732 rowtile launches, 45.6 vs 89.2 ms Q4 GPU time per cycle. The eight-row split reads weights again. [Generic small-M floating WMMA](../../benchmarks/experiments/2026-12-29-glimmer-wmma-CkboI8K5AupI.md) lost 61.57 → 22.99 and only 9/12 sequences matched. That does not test Citri's integer kernel.

### External evidence and attribution

- [Citri measurement notes at 0fba51e](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/benchmark-muse-glimmer.md): use the remeasurement published in `70df978` for engine `d18c387`, not the older table at that revision. Mesa 26.2.4, one XTX, 262,144 context, fixed date, strength 8, 59,253/59,256 Glimmer tokens, 256 outputs, temperature 1, top-p .95, top-k 64. Means of rates excluding first token, 20 draft seeds vs three ordinary; 3.82/4.48 tokens per round. DFlash prefill 1,493/1,488. Secret-code recovery is not a general quality test. Earlier `f9c56c6` greedy 200-output short prompts (high/low): code 144.6/121.1, math 200.7/180.4, prose 104.1/83.1. Do not pool revisions.
- [Enigma d9697ef](https://github.com/jarojarojaro-jaro/7900-xtx/tree/d9697ef512721c160bdfaa62ca6838ac406281a2/muse-glimmer-1.5-30b) applies patches to Citri `986a3d5`. [Raw December 28 rows](https://github.com/jarojarojaro-jaro/7900-xtx/blob/d9697ef512721c160bdfaa62ca6838ac406281a2/muse-glimmer-1.5-30b/citri/common-test.jsonl): filter `kind` code/prose, compute `sum(out)/sum(out/decode)`. Two runs each of seven programming and three prose tasks, T=0, low reasoning, up to 800 tokens including reasoning. Recalculated 139.01 English, 211.89 Python/Java/Rust, 395.16 JSON/edit, 262.30 code overall. Date changes responses. The earlier same-day code build scored 266.44. Same target/draft names as ours, but 16-bit sliding KV and 4-bit full KV; prior HIP used Q8_0 and reused prefixes. This is not an isolated patch gain.
- hipEngine contributors have also optimized Citri. The upstream history includes lhl's [geometry-based IQ selection](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/commit/38d3987), [reusable tails](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/commit/9c7399e), [cached aligned remainders](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/commit/e6ea759) and [paired delta prefill](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/commit/2fe4cbe). These are Qwen4 techniques, not Glimmer speed measurements. Check existing hipEngine counterparts before porting. Cite source file, license and commit for ports.

## Why the weights change the plan

On epyc, `GGUFReader.tensor_data` mapped every Q4_K tensor in both files. Reshape to `(-1, 144)`, pass bytes `4:16` to `unpack_q4_k_scale_min`, compare all eight decoded scales and minima **within each block**. All 108,802,304 target blocks (418 tensors) and 9,984,000 draft blocks (36 tensors) qualified. This is not a property of Q4_K in general. Detect it during packing, never from artifact identity. A single differing coefficient invalidates the compact assumption for that matrix.

[Citri compact.c](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/src/compact.c#L134-L179) interleaves sixteen output rows and stores two half factors per 256 weights. Current T16 takes 148 bytes per block, raw GGUF 144. FP32 effective factors take 136 (8.11% less than T16); original two half bases plus two byte coefficients 134 (9.46% less); half products 132 (10.81% less). These are payload estimates before alignment, not speedups. Rounding the products to half changed 8.50% of scales and 96.33% of minimum products on the target, 8.79% and 95.77% on the draft. Compare exact factors first; do not infer model quality from coefficient counts.

For uniform blocks only, `dot(w,x) = scale256 * sum(q*x) - minimum256 * sum(x)`. A producer can reuse sums across output channels. This narrows the [earlier negative result](../../benchmarks/experiments/2026-12-29-glimmer-sums-wAk67UdXvD3i.md): the current floating path has no such consumer, and arbitrary blocks need separate corrections. Reassociation is not generally bit exact. Citri uses a token-wise INT8 activation scale and INT32 dot products with grouped corrections; test independently of the storage change.

[Citri's verifier](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/shaders/muse_verify_int8.comp) builds operands in registers, splits adjacent groups across waves, and shares a weight pass across sixteen rows. At `89e5766`, eight/sixteen rows cost 21.1/23.4 ms at 2,365 context, 21.6/24.5 at 20K and 22.8/27.0 at 66,229. Compare scaling, not absolute times against our trace.

[Citri's tree](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/lib/citri/engine/museglimmer15/rx7900xtx/dflash2.rb#L110-L230) ranks paths by calibrated conditional probability, expanding the most reachable child or sibling. Extra rows must repay their cost at the current pace. Target draws select the path; siblings must not see one another. Citri reports branches improving English 137.2 → 147.7 and Python 159.8 → 166.3; Enigma's `citri/draft-tree.patch` reports prose 96.0 → 114.5 and code 200.8 → 216.9. Those tests differ. Start from our `hipengine/speculative/generic.py`, Muse selector and Qwen3.5 tree plumbing. Glimmer currently advertises greedy chain only.

## Experiment register

IDs are stable. A candidate is not implemented simply because a sibling path exists. Record keep, reject, existing coverage or concrete blocker per ID. Re-rank after each material win.

### P0 A — reduce verification cost

| ID | Test |
|---|---|
| A1 | Detect uniform Q4_K metadata per matrix; exercise mixed fallback. |
| A2 | Losslessly compact redundant coefficients; verify round trip. |
| A3 | Interleave 16-row strips for aligned vector reads. |
| A4 | Compare FP32 products, original factors and FP16 products separately. |
| A5 | Remove repeated coefficient extraction in ordinary single-token decode. |
| A6 | Preserve reduction order for compact exact 2–8-row verification. |
| A7 | Reuse one weight pass across 9–16 exact rows; check spills. |
| A8 | Produce activation sums once per uniform group. |
| A9 | Fuse INT8 preparation across consumers of the same activation. |
| A10 | Dedicated 16-row INT8 WMMA, INT32 sums and grouped correction. |
| A11 | Build matrix operands in registers rather than staging weights. |
| A12 | Coordinate K splits across adjacent cache lines. |
| A13 | Unpack nibbles by whole words; inspect generated permutes. |
| A14 | Pipeline the next weight and activation group during computation. |
| A15 | Specialize narrow KV and attention gate outputs for occupancy. |

### P0 B — commit more tokens per round

| ID | Test |
|---|---|
| B1 | Retain conditional successor scores from DFlash2 without a full logits download. |
| B2 | Choose chain length by cumulative survival probability. |
| B3 | Calibrate reliability by depth on training prompts; test held-out prompts. |
| B4 | Fill eight rows with a tree rather than a chain. |
| B5 | Use ancestor masks and branch positions in sliding and full attention. |
| B6 | Compact accepted KV and hidden taps only; test rollback and resume. |
| B7 | Fill sixteen rows once wide verification pays. |
| B8 | Maximize expected committed tokens per millisecond, not acceptance alone. |
| B9 | Select narrow vs wide from marginal benefit, including draft cost. |
| B10 | Keep candidate selection and path indices on GPU. |
| B11 | Combine request-local prompt lookup with neural proposals. |
| B12 | Target-corrected sampled speculation; check penalties, RNG and stop semantics. |

### P1 C — remove overhead outside projections

| ID | Test |
|---|---|
| C1 | Fuse normalization, maximum and activation quantization. |
| C2 | Prepare downstream activations while producing SwiGLU. |
| C3 | Fuse residual addition and normalization. |
| C4 | Skip draft quantizations with no reader. |
| C5 | Schedule independent draft K/V together. |
| C6 | Load weights with activations in small normalization steps. |
| C7 | Fuse top-k and selector preparation. |
| C8 | Score extra draft positions only for promising rounds. |
| C9 | Remove host waits between selection and state commit. |
| C10 | Reuse width-specific graphs and scratch across switches. |
| C11 | Calculate attention gates next to the consumer. |
| C12 | Remove redundant barriers after checking dependencies and emitted instructions. |

### P1 D — prompt processing

Compare [Citri's matrix shader](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/shaders/muse_matrix_int8.comp), `muse_prompt_attention.comp` and Enigma's `citri/newer-citri.patch`.

| ID | Test |
|---|---|
| D1 | Consume the same compact Q4_K layout in prefill and decode. |
| D2 | INT8 WMMA prefill with group corrections. |
| D3 | 64-token, four-wave tiles to lower shared memory per workgroup. |
| D4 | Sweep 512, 1,024 and larger prompt chunks across context sizes. |
| D5 | Reuse producer sums, maxima and norm statistics. |
| D6 | Prefetch next KV page while multiplying the current page. |
| D7 | Split attention by live spans rather than context capacity. |
| D8 | Reuse short-tail schedules instead of padding a full chunk. |
| D9 | Unpack compressed KV directly inside attention tiles. |
| D10 | Isolate hidden taps, draft injection and duplicated prefill work. |
| D11 | Schedule cold, cached and continuation workloads separately. |

### P1 E — HIP cross-checks

Inspect Enigma `lds.patch`, `long-context.patch`, `prefix.patch` and [dual-XTX adaptive patch](https://github.com/ushotmireal/muse-glimmer-rdna3/blob/eccf63f7e169ee141e46102b9c9cd04de5737e33/patches/02-adaptive-rdna3.patch). Port mechanisms, not dual-device assumptions.

| ID | Test |
|---|---|
| E1 | Store only live RDNA3 mirrored matrix accumulators. |
| E2 | Reduce shared-memory reduction buffers for small rows. |
| E3 | Use `__mul24` only after bounding signed operands and products. |
| E4 | Audit lane permutations and eliminate byte reconstruction. |
| E5 | Consume Q8 KV directly without whole-tile conversion. |
| E6 | Learn cost separately from acceptance; a full block says nothing about the next token. |
| E7 | Compare 3/7/15 proposals with the 4/7 streak policy. |
| E8 | Compare RDNA3 top-k and selector reductions. |

### P2 F — long contexts and serving

| ID | Test |
|---|---|
| F1 | Higher precision sliding KV and compressed full KV; gate long retrieval. |
| F2 | Checkpoint after the system message. |
| F3 | Reuse repeated document and system prefixes. |
| F4 | Retain conversation branches across edits. |
| F5 | Prefetch RAM/disk checkpoints; bound resources and isolate tenants. |
| F6 | Cancel disconnected clients during prefill and restore valid state. |
| F7 | Reuse cleared session buffers without leaking prior state. |
| F8 | Restore compatible target and draft state together. |
| F9 | Specialize short vs long verification attention. |
| F10 | Remove duplicate resident layouts; measure peak memory during conversion. |

## Execution and gates

0. Build pinned upstream and patched Enigma. Capture device, compiler, driver, flags, weight fingerprints and actual KV precision. Run `bin/citri-bench ordinary --prompt english` and `bin/citri-bench dflash --prompt python` plus reciprocal modes on the frozen prompts. Separate published-profile reproduction from matched greedy comparisons on local weights. Fix date, template, strength, IDs, sampling, context, concurrency, cache reuse and output cap. Include canonical and held-out English, Japanese, mixed, code, Enigma prose/programming and Strata. Log first-token latency, prefill, decode excluding first, wall, peak allocation, accepted tokens, forwards and time per round. No cross-host ratio.
1. A1–A7: start exact. Compare FP64 and ordinary decode; test malformed and nonuniform data, boundaries, tails, graph replay and selected variants. Measure pack time, residency and total requests.
2. A8–A15 and E1–E4: compare integer and exact arms at identical shapes. Keep changed arithmetic separate. Inspect ISA, traffic, occupancy and stalls.
3. B1–B6 can start with eight rows. Compare chain, confidence, fixed tree and cost-aware tree before B7–B12 and E6–E8. Test siblings, branch-only rollback, context boundaries, stop tokens, repeated requests and sampling distribution.
4. Reprofile. Prioritize C and D10 by recoverable time. Do not double count overlapping work.
5. D, E5 and F: test long contexts, cached tails, branch ownership, cancellation and cleanup, not just warm throughput.

Use [optimization procedure](../OPTIMIZATION.md), [quality gates](../EXECUTION-PROFILES.md), [tests](../TESTING.md) and [benchmark rules](../BENCHMARK.md). Alternate arms after warmup with at least three repeats and held-out confirmation. Keep only end-to-end wins. Require exact IDs where promised; otherwise check precision-class FP64 bounds, deterministic replay, gold NLL and task battery. Report fallback reasons. Record rejected mechanisms in `benchmarks/experiments/`. Never infer quality from speed or one matching response.

### Planning targets, not forecasts

| Metric | Reference | First | Stretch |
|---|---:|---:|---:|
| Ordinary decode tok/s | 35.93 | 40 | 45+ |
| Canonical aggregate DFlash2 tok/s | 71.64 | 100 | 130+ |
| Prose / code tok/s | ~60 / ~65 | 90 / 110 | 120+ / 150+ |
| Ordinary prefill tok/s | 1,205 | 1,350 | 1,500+ |
| Round ms | 48.29 | 35 | 28 |
| Tokens/round | 3.46 | 4 | 4.5+ |

Illustrative tok/s = `1000 × committed transitions / round ms`, rounded. Both axes matter.

| ms | 3.5 tokens | 4 | 4.5 | 5 |
|---:|---:|---:|---:|---:|
| 45 | 78 | 89 | 100 | 111 |
| 40 | 88 | 100 | 112 | 125 |
| 35 | 100 | 114 | 129 | 143 |
| 30 | 117 | 133 | 150 | 167 |
| 25 | 140 | 160 | 180 | 200 |
