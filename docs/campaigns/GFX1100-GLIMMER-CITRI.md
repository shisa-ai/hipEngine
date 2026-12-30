---
status: current
owns: gfx1100 Muse Glimmer 1.5 Citri comparison, experiment sequence and acceptance criteria.
---
# gfx1100 Glimmer 1.5: Citri optimization campaign

Opened 2026-12-29 against hipEngine `8999d5705c`. **The integer verifier now shares one compact weight layout with prefill and ordinary decode and is the gfx1100 `production` route for greedy DFlash.** It checks a sixteen-row proposal tree in one pass. In the [latest uncached W7900 comparison](#finish-rotary-in-the-projection-kernel), wall time was within 0.13% of Citri. Citri still decoded faster. `production` and `fast` can change greedy text relative to `strict`; use `strict` for exact ordinary-decode arithmetic. See the [production promotion gate](#production-promotion-gate).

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

[Citri's tree](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/lib/citri/engine/museglimmer15/rx7900xtx/dflash2.rb#L110-L230) ranks paths by calibrated conditional probability, expanding the most reachable child or sibling. Extra rows must repay their cost at the current pace. Target draws select the path; siblings must not see one another. Citri reports branches improving English 137.2 → 147.7 and Python 159.8 → 166.3; Enigma's `citri/draft-tree.patch` reports prose 96.0 → 114.5 and code 200.8 → 216.9. Those tests differ. Start from our `hipengine/speculative/generic.py`, Muse selector and Qwen3.5 tree plumbing. At the campaign baseline Glimmer advertised greedy chain only.

## First campaign results: epyc W7900, 2026-12-29

**Keep the exact verifier and calibrated trees.** On held-out requests the trees reduced total wall time from 68.196 to 64.999 seconds. They did not close the gap to Citri. The fastest integer experiment used a second copy of the weights. It was not the production route.

These are separate paired experiments, not successive points on one speed curve. Unless noted, the hipEngine runs used TheRock 10.2, Glimmer 1.5 UD-Q4_K_XL, the Q4_K_M draft, BF16 KV, one request, no prefix reuse, and `LLM.generate_speculative_detailed`. Canonical runs used four 512-token inputs and 129 greedy outputs ignoring EOS. Rates count transitions after the first token. See the linked experiment entries for schedules and controls.

| Comparison | Measurement | Decision |
|---|---|---|
| [Citri and Enigma, local weights](../../benchmarks/experiments/2026-12-29-glimmer-citri-controls-hm5SFOxDIIzi.md) | On code, 126.11 vs 190.71 emitted tokens/s. Verification took 25.362 vs 25.637 ms, but emitted 3.765 vs 5.818 tokens per round. | Learn from the proposal policy. Neither build matched its own ordinary greedy text on any canonical prompt. Do not claim equal quality. |
| [Citri sampled Strata](../../benchmarks/experiments/2026-12-29-glimmer-strata-SYV7o33pgRzX.md) | English 126.32 and Python 138.31 emitted tokens/s on the W7900. | Different sampling, context and cache state from canonical greedy runs. |
| [Exact packed loads](../../benchmarks/experiments/2026-12-29-glimmer-packed-wsOoTZDpUsKj.md) and [4/7 chain](../../benchmarks/experiments/2026-12-29-glimmer-depth-8zjYaaXnlrIN.md) | Packed loads: 65.85 → 68.76 tokens/s. Widening after a full-accept streak: 28.747 → 27.392 seconds total. | Keep both. The streak still controls chain widths; a fully accepted block does not measure the next token. |
| [B1–B6, B8–B11, E6: calibrated tree](../../benchmarks/experiments/2026-12-29-glimmer-calibrated-EYRVLxNmmmwu.md) | Canonical wall 27.599 → 27.580 seconds. Held-out: 1,383 → 1,254 rounds, faster on eight of ten prompts, all 30 outputs matched greedy. | Keep `d31c3b19be`. Score conditional edges on device, rank paths on the host and compact the winning KV and taps on device. Full device-side selection remains open. SQL copy and rate limiter regressed. |
| [B7, B12, E7: width and sampling](../../benchmarks/experiments/2026-12-29-glimmer-wide-6mVnRbwOroVn.md) | Default 71.03, fixed three 65.93, sixteen-row tree 50.08 tokens/s. The wide tree saved passes but raised round time from 51.12 to 97.36 ms. All four seeded samples matched ordinary draws. | Reject forced widths. `9719285fbd` samples reachable target rows only. This is not draft-distribution rejection sampling. |
| [A1–A7: compact exact weights](../../benchmarks/experiments/2026-12-29-glimmer-compactends-ZatNepdBHYEN.md) | Single-token median wall 4,038 → 4,166 ms. Deep verification 43.50 → 32.62 tokens/s. [Aligned short verification](../../benchmarks/experiments/2026-12-29-glimmer-compact136-36xwQJewZmIp.md) also slowed down. | Keep the lossless packer, not these kernels. FP16 coefficient products are not an exact substitute for FP32. |
| [A8–A15, E1–E4: integer matrix verification](../../benchmarks/experiments/2026-12-29-glimmer-int8-tIe1moLDlWn4.md) | At fixed depth, 102.20 → 53.46 ms per round. Against the earlier adaptive chain, 72.07 → 93.95 tokens/s. Only six of twelve outputs matched greedy. | `282b67eb67` registers the operator. It does not change generation defaults. Both split schedules passed the 48-text likelihood screen, not a full production qualification. |
| [D1–D3: INT8 prefill](../../benchmarks/experiments/2026-12-29-glimmer-panel-uq6tFW97Hes4.md), [D4, D8: chunk sizes](../../benchmarks/experiments/2026-12-29-glimmer-chunk-5agRZbVy1Wiz.md) | At 2,048 tokens, 1,250.98 → 984.92 prefill tokens/s. The 512-token chunk helped the 513-token tail but lost to 1,024 at both longer lengths. | Keep the existing prefill kernel and 1,024-token chunks. |

### Integer quality follow-up

On the same W7900 and weights, the registered eight-split operator and exact verification both recovered **16/16** numbers from `qwen4exp-long-retrieval-v1.jsonl`. The arms shared a low-effort BF16 prompt prefill and teacher-forced gold answers in blocks of up to sixteen. The integer arm repeated three times with identical logit hashes. This tests verification, not compressed KV or integer prefill.

Both arms also passed four greedy smoke checks with fifteen proposals: a JSON object containing an array of primes, the Japanese capital in Japanese, a Python doubling function checked by syntax tree, and a typed Paris weather call. These were small checks, not a general code-execution or agent benchmark. The exact-output contract and the memory cost still rule out substituting this prototype for ordinary verification.

### Single-layout verifier

On gfx1100, `production` and `fast` select `uniform_int8_bf16` for greedy DFlash; `strict` preserves exact verification. The loader checks the existing T16 scale and minimum planes. Eligible projections share activation preparation within each group and read the original tiles directly. Other projections keep their decode kernels. Requests with logit processing or sampling still use target draws. Integer greedy verification keeps only prompt KV for reuse.

On the W7900, `LLM.generate_speculative_detailed` ran the four canonical prompts with the same target and draft as above, context 4,096, prefix cache off, temperature zero, EOS ignored, 129 outputs. After one warm pass per profile, three passes in separate processes gave the following totals. Decode excludes the first token. These are sequential profile runs, not a paired estimate of the kernel alone.

| Profile | Rounds | Decode tokens/s | Total wall (s) | Greedy matches | Peak engine bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production, calibrated trees | 423 | 73.21 | 27.232 | 12/12 | 19,304,461,832 |
| Fast, up to 15 proposals | 306 | 91.93 | 22.894 | 6/12 | 19,330,977,864 |

All fast sequences matched the two-layout INT8 prototype. At the same fixed depth of 15, alternating exact and direct INT8 verification gave 100.93 and 55.07 ms per round respectively. That comparison is against deep exact chains, not the production tree policy.

`hipengine.core.memory.memory_stats()` recorded the same load peak for both profiles: 19,206,126,528 bytes including 15,325,260,288 bytes in 417 uniform target matrices. Each had only a `tiles` allocation. The request peak difference was 25.29 MiB. Both returned to zero tracked bytes after close. These counters exclude driver and library allocations and do not establish XTX capacity.

**The initial chain's canonical speedup did not generalize.** Alternating the two verifier policies in one loaded session on ten held-out prompts from `laguna-target-ar-code-general-ja-heldout` and `mtpbench-code-repetition` gave 64.012 seconds for production versus 67.850 for fast (63.11 vs 59.36 decode tokens/s). After warmup, fast lost on six prompts and matched production IDs on 6/30 runs. Production remained the exact default at that point; later tree and kernel changes and the [production promotion gate](#production-promotion-gate) superseded this chain-era result. The profiler confirmed 30,024 direct T16 projection launches and no duplicate-layout projections on the canonical code warmup and replay.

The integrated verifier passed `scripts.quality_gate.evaluate` on 10,335 gold tokens, including retrieval: mean change +0.000028 nats/token against exact verification, 16/16 numbers recovered by both arms and no deterministic replay mismatches on the repeated subset. Both policies passed the four smoke checks above. These results do not imply identical greedy sequences.

### Fast tree and projection follow-up

The W7900 comparisons below used the same four canonical and ten held-out prompts, alternating arms for three passes after warmup. Each change preserved all 42 fast outputs, not necessarily ordinary greedy outputs. Times cover all requests, including prompt processing. Each row has its own paired control.

| Change | Total wall, seconds | Decision |
| --- | ---: | --- |
| [Use 15 tree nodes instead of a chain](../../benchmarks/experiments/2026-12-29-glimmer-int8tree-pcbWUqlIiJO0.md) | 91.328 → 77.794 | Keep. The tree needed fewer rounds on every prompt. |
| [Calibrate odds as in Citri](../../benchmarks/experiments/2026-12-29-glimmer-odds-9pv9Hr7xi4qH.md) | 77.558 → 78.522 | Reject. Both workloads slowed down. |
| [Adapt draft depth without reducing tree size](../../benchmarks/experiments/2026-12-29-glimmer-treedepth-3n2ch9s2ViWs.md) | 77.753 → 75.080 | Keep. Cheaper rounds paid for the extra forwards. |
| [Share INT8 scratch with the drafter](../../benchmarks/experiments/2026-12-29-glimmer-draft8-EL6X9pRgA6my.md) | 74.887 → 72.090 | Keep. Prompt injection stays unchanged. |
| [Vector loads with lane exchange](../../benchmarks/experiments/2026-12-29-glimmer-vec-LRoVzQHvnZT2.md) | 72.229 → 72.379 | Reject. All three passes slowed down. |
| [Store BF16 after FP32 reduction](../../benchmarks/experiments/2026-12-29-glimmer-fuse-che4Uo132JIO.md) | 72.161 → 68.816 | Keep. The verifier no longer allocates a temporary FP32 result. |
| [Issue weight and activation reads together](../../benchmarks/experiments/2026-12-29-glimmer-early-4uPZxVJZsaOr.md) | 68.769 → 68.669 | Keep. Small gain each pass. |
| [Interleave activation fragments](../../benchmarks/experiments/2026-12-29-glimmer-inter-pWB4i5yHxftH.md) | 68.648 → 70.516 | Reject. Slower with the same rounds. |
| [Specialize full verification tiles](../../benchmarks/experiments/2026-12-29-glimmer-full-ERWnpBbJok27.md) | 68.634 → 67.286 | Keep bounds checks for partial tiles. |
| [Restore full draft depth](../../benchmarks/experiments/2026-12-29-glimmer-redepth-BMPuJEHDdV0Y.md) | 67.264 → 65.957 | Keep. After fusion, fewer rounds beat adaptive depth. |
| [Shorten prompt matches](../../benchmarks/experiments/2026-12-29-glimmer-short-RA9Me2NOPOFI.md) | 66.071 → 66.108 | Reject. More hits but more rounds. |
| [Group transpose stores by lane](../../benchmarks/experiments/2026-12-29-glimmer-slab-PMRWcI4fgF85.md) | 66.035 → 65.909 | Keep. Small gain each pass. |
| [Use matrix cores for draft convolution coefficients](../../benchmarks/experiments/2026-12-29-glimmer-conv-SFrpE76dBWxt.md) | 65.969 → 64.527 | Keep. Three more rounds, but lower wall time. |
| [Load scales and sums early](../../benchmarks/experiments/2026-12-29-glimmer-meta-fqhEaPBg54Ga.md) | 64.514 → 62.443 | Keep. No arithmetic change. |
| [Broadcast scales and sums](../../benchmarks/experiments/2026-12-29-glimmer-broadcast-IQCmE00cKbOe.md) | 62.431 → 62.173 | Keep. One pair per lane. |
| [Cache draft bindings and queue KV copies](../../benchmarks/experiments/2026-12-29-glimmer-async-Qyq4qIDZ3Tjj.md) | 62.131 → 62.131 | Reject. No repeatable gain. |
| [Fit ranking on fast draft paths](../../benchmarks/experiments/2026-12-29-glimmer-fitrank-UFzSfyJXYoy5.md) | 62.173 → 62.483 | Reject. Canonical gains did not generalize. |
| [Reuse transpose storage for reduction](../../benchmarks/experiments/2026-12-29-glimmer-union-YyCJt2CsYgLj.md) | 62.234 → 62.132 | Keep. Small gain each pass. |
| [Share draft activations across projections](../../benchmarks/experiments/2026-12-29-glimmer-reuse-3WiNJ5ZbO2Zj.md) | 62.114 → 62.050 | Keep. Reuse stops at a fallback or a new input. |

**Citri still leads on all four canonical prompts.** On the W7900, the integrated `fast` route at `3f32f4a894` gave the following median decode rates in `LLM.generate_speculative_detailed` (128 tokens after the first, three warm repeats, prefix cache off). The [local controls](../../benchmarks/experiments/2026-12-29-glimmer-citri-controls-hm5SFOxDIIzi.md) used the same prompt IDs and output limit but resumed from checkpoints. Generated text differed, so these timings do not establish quality parity.

| Decode tokens/s | Code | English | Japanese | Mixed JA/EN |
| --- | ---: | ---: | ---: | ---: |
| hipEngine fast | 91.30 | 173.18 | 105.27 | 234.43 |
| Citri | 126.11 | 246.85 | 278.60 | 297.73 |
| Citri with Enigma patches | 190.71 | 275.58 | 243.58 | 296.37 |

In the paired draft reuse run, aggregate decode was 130.82 tokens/s on canonical prompts and 94.04 on held-out prompts. Code emitted 4.129 tokens per round. That exceeds unpatched Citri's 3.765, so acceptance alone cannot close the gap. hipEngine's 45.391 ms per code round includes drafting and host work; Citri's `verify_run` covers verification only.

### Compact fast verifier and uncached comparison

**The held-out gap is mostly time per round.** Over nine equal-length held-out prompts, hipEngine needed 906 rounds to Citri's 900, but took 37.25 ms per round to Citri's 30.02 ms. The gap on the four canonical prompts also depends on how many tokens the tree commits, particularly on Japanese text.

Since `3f32f4a894`, the fast drafter [shares preparation across generated K/V](../../benchmarks/experiments/2026-12-29-glimmer-inject-QcKDsSPq0HX3.md) and [borrows normalization scratch for the input projection](../../benchmarks/experiments/2026-12-29-glimmer-fc-0C42C7KIGe1r.md). The [first prediction comes directly from prefill](../../benchmarks/experiments/2026-12-29-glimmer-seed-VlxriWRSGCOl.md). A final root can skip the draft, and finished requests skip the last cache update. The tree path uses one wave for query staging, skips the chain walk, reads IDs and scores together, transforms logits in the greedy reduction and uploads graph inputs together. [A wider tree](../../benchmarks/experiments/2026-12-29-glimmer-widetile-HuK6KAjv9yKJ.md) saved rounds but lost time. [Draft graph segments](../../benchmarks/experiments/2026-12-29-glimmer-segment-7Akj3Y3ajIKx.md) failed to reproduce a win.

[One compact layout](../../benchmarks/experiments/2026-12-29-glimmer-compact-matrix-febwdpKlOdrP.md) now serves the fast target and draft, including prefill and exact target draws. The loader detects uniform coefficients per matrix and stores exact FP32 factors. With the same 1,197 rounds and 42 fast outputs, alternating the old T16 and compact layouts reduced total wall time from 56.826 to 54.175 s. The 453 target and draft matrices saved 1,362,396,672 bytes. Ordinary-only loads stay on T16: compact weights slowed ordinary code decode from 35.58 to 34.70 tokens/s in draft-attached sessions. The compact verifier passed the gold checks at +0.00132 nats/token versus exact verification over 10,335 tokens, recovered 16/16 numbers and passed the four smoke tasks.

[Uncached W7900 controls](../../benchmarks/experiments/2026-12-29-glimmer-uncached-hmbNfKljwQvX.md): same target, draft and prompt IDs, context 4,096, temperature zero, one request at a time, one warm pass and three measured passes per engine. Both Citri builds reported zero cached tokens. They stopped after 56 tokens on the Rust copy task; hipEngine ignored EOS. Exclude that task here, but retain it in all hipEngine A/B runs. Rates below are total tokens after the first divided by total decode seconds. Wall time covers all 39 requests, including prompt processing. The API calls and generated texts differ; this is not a quality comparison.

| W7900 engine | Canonical tokens/s | Held-out tokens/s | All tokens/s | ms/round | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| hipEngine fast, compact | 161.07 | 102.39 | 115.32 | 37.286 | 52.664 |
| Citri | 208.49 | 127.93 | 145.19 | 30.160 | 41.887 |
| Citri with Enigma patches | 243.09 | 126.83 | 148.71 | 30.324 | 44.752 |

`rocprofv3 --kernel-trace` on the warm compact code request measured 23.84 ms per round in target projections. Reading their 14,082,671,616 bytes once at 864 GB/s would take 16.30 ms, a theoretical lower bound. Draft projections took 3.10 ms for INT8 and another 1.47 ms for the convolution coefficients. That last kernel computes a 32-row tile for 16 rows. These are summed GPU durations, not interchangeable with Citri's host-side verification timer.

### Full tiles and prompt handoff

At `14b5858b27`, `LLM.generate_speculative_detailed` took 50.147 s for all 42 requests (median pass 16.711 s). On the 39 requests of equal output length above, decode reached **123.52 tokens/s** at 34.992 ms per round, including drafting. Wall time was 48.615 s. The mixed JA/EN prompt beat both Citri builds at 314.60 tokens/s, but Japanese alone reached only 149.64. The latter needed 72 rounds versus 45 for Citri and 51 for patched Citri. The generated sequences differed.

Each row below is a separate alternating W7900 comparison against the preceding implementation, with the [same 42 requests](../../benchmarks/experiments/2026-12-29-glimmer-int8tree-pcbWUqlIiJO0.md). All fast output IDs matched within each pair. The draft changed which paths it proposed, not which tokens the target selected.

| Change | Total wall (s) | What changed |
| --- | ---: | --- |
| [Compute the draft's 16-row convolution coefficients without padding to 32](../../benchmarks/experiments/2026-12-29-glimmer-conv16-4FGLx1h9ScXW.md) | 54.176 → 52.909 | 1,197 → 1,191 rounds. Different draft rounding helped two prompts and hurt two others. |
| [Group full-tile projections](../../benchmarks/experiments/2026-12-29-glimmer-projgroup-EQgbRkDDa8YD.md) | 52.862 → 51.263 | 417 → 209 target projection launches per round. Gold checks matched the compact verifier above. |
| [Pass prompt features directly to the drafter on device](../../benchmarks/experiments/2026-12-29-glimmer-prompt-taps-6WFAl2HCU2KV.md) | 51.341 → 50.253 | Mean wall time outside decode fell by 82.0 ms per 512-token request. Decode was essentially unchanged. |

Sharing [one activation tile across gate and up](../../benchmarks/experiments/2026-12-29-glimmer-pairtile-qrfYYFJYeyI9.md) and [exchanging packed words across half-waves](../../benchmarks/experiments/2026-12-29-glimmer-weightword-PRmIv9u064w2.md) both lost on all three passes. The latter reduced loads and register use, but neither change made generation faster.

[Retain the warm verification graph](../../benchmarks/experiments/2026-12-29-glimmer-retained-h2QCITbfPnv9.md) (`4774389ea1`): the 42 requests took 50.248 s with HIP replay and 49.911 s using a retained PM4 command buffer for the same graph. A fresh alternating comparison gave 50.320 → 49.936 s. Lowering the graph cost 82 ms, so automatic selection waits for 256 HIP launches. All 1,050 measured trees in the confirmation ran on PM4. Chains stayed on HIP. Both methods produced identical logits, draft features and KV writes in three probes and identical outputs on all 42 requests.

[Narrower prefill tiles](../../benchmarks/experiments/2026-12-29-glimmer-short-prefill-kjKTisuDPdOT.md) cut mean prefill time from 115.705 to 84.128 ms on the 30 short requests. All 30 improved. The 512-token prompts took the same path as before. Total wall fell from 49.746 to 48.822 s with unchanged outputs and round counts. The integrated run took 48.868 s.

[Spread INT8 workgroups across pairs of compute units](../../benchmarks/experiments/2026-12-29-glimmer-compute-units-Z97apgpe78B5.md), but keep exact projections and prompt processing on single compute units. Changing both slowed short prefill from 84.53 to 90.36 ms. Changing only INT8 reduced total wall time from 48.928 to 48.546 s and from 48.904 to 48.490 s in a fresh reverse-order run. All six passes improved with the same output IDs. In the warm code trace, target projections took 22.733 ms per round, including 11.428 ms for the gate and up projections and 5.760 ms for the down projection.

**Round time accounts for 4.853 s of the remaining 5.136 s gap to unpatched Citri.** The integrated run took 48.461 s across 42 requests. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), hipEngine took 47.023 s at 125.78 decode tokens/s (178.29 canonical, 111.22 held-out). Its 1,155 rounds averaged 34.362 ms against 1,140 at 30.160 ms for Citri. Charging the 15 extra rounds at Citri's rate adds 0.452 s. Time outside decode offsets 0.169 s. This is an accounting breakdown, not a projected speedup. Outputs differ.

### What still costs time at `044f4dd9f1`

**Slower rounds do not identify the cause.** A warm `rocprofv3 --kernel-trace` of the 512-token code prompt on the W7900 counted 30 rounds. Split the trace at draft and target embeddings, and count work from `dspine_concat_taps` to the next draft separately. The target's output projection had the lowest effective weight throughput, but the much larger gate/up projection left more absolute time above the bandwidth limit.

| Work | GPU busy ms/round | Dispatches/round |
| --- | ---: | ---: |
| Target projections, including head | 22.733 | 209 |
| Other target work | 3.608 | 531.1 |
| Draft, including shared head | 5.062 | 160 |
| Inject generated features and update state | 0.492 | 43.1 |
| Total | 31.896 | 943.2 |

The profiled HIP graph took 37.337 ms per round from the first to the last dispatch. The **unprofiled** code comparison averaged 35.162 ms per round with 28 PM4 tree launches and two HIP graph launches per request. Subtracting busy time on one transport from wall time on the other does not measure dispatch overhead. Measure each fusion through generation.

- **Draft:** non-causal attention took 0.840 ms per round. At four query heads per KV head, the one-token kernel fills only four of 16 matrix rows. [Removing scratch spills and padding shared memory](../../benchmarks/experiments/2026-12-29-glimmer-draft-registers-u1e7XjPfLRFJ.md) saved less than the timing floor.
- **Producers:** 209 target `prepare_groups` launches cost 0.472 ms; 52 separate SiLU products cost 0.226 ms. The draft added 21 preparations. [Citri's normalization](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/shaders/muse_norm_scalar.comp) uses a scale per token. hipEngine needs one scale and sum per 256 values. [Citri's paired gate/up tile](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/blob/0fba51e8126c7398ae5e3ded122c99764e31600a/shaders/muse_verify_int8.comp#L31-L37) computes eight channels of each matrix in the same tile, unlike the earlier two-tile experiment.
- **Weights:** divide compact payload by measured kernel time, not by round time. Output projection: 1.717 ms at 439 GB/s, down: 5.760 ms at 637 GB/s, gate/up: 11.428 ms at 643 GB/s. Matching down's rate would save an estimated 0.536 ms on output projection. These rates assume one read per weight, not measured DRAM traffic. Storing two half factors instead of two floats would remove 2.94% of weight bytes but change the arithmetic of every reader of that layout.

### Split-key draft attention

[Fill a matrix tile with four draft tokens and four query heads each](../../benchmarks/experiments/2026-12-29-glimmer-draft-splits-mE9ewKrx0u8l.md), then divide the keys among up to 32 waves. Packing alone cut draft attention from 0.840 to 0.774 ms per code round. Splitting every 16 keys cut it to 0.186 ms including the merge, which reuses the drafter's idle logits buffer. Splitting every 32 keys was faster in the trace (0.139 ms) but needed nine more rounds on canonical prompts. All three variants returned the original fast output IDs.

The 16-key schedule won eight of nine timing passes. In the fresh reverse-order comparison, wall time fell from 48.460 to 48.036 s. Faster rounds saved 0.222 s and six fewer rounds saved 0.206 s, partly offset by time outside decode. At the full draft window, a 2,176-token code prompt plus 65 outputs took 35.208 ms per round versus 36.509 for the padded single-token fallback. Both took eight rounds.

On the 39 equal-length requests, the integrated fast path reached **127.52 decode tokens/s** (181.34 canonical, 112.66 held-out). Wall time was 46.494 s versus Citri's 41.887 s. Of the 4.608 s difference, 4.584 s came from round time. This is a separate integrated run, excluding only the Rust copy prompt. The timing decision above includes all samples from the four-arm trial.

### Prepare INT8 activations inside the producers

The [normalization kernel](../../benchmarks/experiments/2026-12-29-glimmer-norm-int8-fP2h1u24F60a.md) stages each rounded row in shared memory. One wave then writes the codes, sum and scale for each group of 256. Keeping the values in registers instead made the reductions span eight waves and slowed generation. The [SwiGLU producer](../../benchmarks/experiments/2026-12-29-glimmer-silu-int8-1hAuU1SbBcH2.md) computes and quantizes each group in a single wave. Both preserve the old BF16 rounding points. A mixed group still gets a BF16 buffer for its non-integer readers.

[Combining both changes](../../benchmarks/experiments/2026-12-29-glimmer-producer-handoff-sSSulQ2iB3TE.md) reduced the captured target tree from 738 to 582 dispatches and eliminated five more launches per draft. The first comparison took 48.018 → 47.435 s. The reverse-order confirmation took 47.919 → 47.334 s. All six passes improved, with the same 1,185 rounds per arm in each comparison. The integrated run reproduced all 42 previous fast outputs and 42 production controls.

On 39 matched requests, hipEngine reached **129.68 decode tokens/s** (183.97 canonical, 114.65 held-out) versus Citri's 145.19. It took 45.873 s versus 41.887 s. The remaining 3.987 s breaks down into 3.930 s for slower rounds, 0.181 s for six extra rounds and a 0.124 s advantage outside decode. This comparison uses equal lengths, not equal generated text.

### Pair the gate and up projections

**Two aligned tiles won all three full passes.** [Citri's 8+8 tile and hipEngine's 16+16 alternative](../../benchmarks/experiments/2026-12-29-glimmer-swiglu-tiles-YINpgdFQxfYC.md) both write one BF16 product instead of two separate matrices. The 8+8 schedule led in the warm HIP code trace, 11.300 vs 11.342 ms per round including quantization. But generation with retained PM4 trees took 46.941 s for 8+8 and 46.763 s for 16+16, against 47.323 s for the old path. All schedules reproduced the 42 output sequences and 1,185 rounds.

[Writing INT8 directly](../../benchmarks/experiments/2026-12-29-glimmer-swiglu-stats-WebASWRL1twF.md) removed 52 more dispatches but took 47.184 s. Each workgroup had to own all 256 values for one scale, leaving only 78 blocks per layer. Keeping the quantizer separate lets the paired projection use 1,248 blocks. Publishing partial maxima for the quantizer did not improve on the 8+8 tile alone.

[The integrated 16+16 projection](../../benchmarks/experiments/2026-12-29-glimmer-swiglu-tiles-YINpgdFQxfYC.md) won all six paired passes: 47.462 → 46.858 s, then 47.466 → 46.866 s with the order reversed. The warm code trace measured 11.310 ms per round including quantization. Narrow projections, mixed weights and partial tiles retain the separate gate and up outputs. Gold scores, retrieval and both sets of output IDs were unchanged.

The default fast run took 46.821 s. On the 39 matched requests it reached **131.56 decode tokens/s** (186.75 canonical, 116.29 held-out), taking 45.318 s versus Citri's 41.887 s. Slower rounds account for 3.382 s of the 3.431 s gap. The attention output projections still took 1.724 ms per code round, or an estimated 437 GB/s of weight payload versus 646 GB/s for the down projections.

### Output projections and exact weight factors

[Changing the attention output split](../../benchmarks/experiments/2026-12-29-glimmer-output-splits-CIYM36Q6RSeF.md) failed on all six alternatives. Reducing the number of waves to two or four slowed the kernel. Sixteen waves cut target output projection time from 1.724 to 1.668 ms per code round, but changed the reduction order and cost 42 extra rounds over the full set. Pairing tiles and unrolling the loop kept the outputs but lost time. Keep eight waves.

[Half-precision scale and minimum products](../../benchmarks/experiments/2026-12-29-glimmer-fp16-product-vZ636xGyPZ1U.md) saved 0.493 ms per code round in target projections. They passed the gold and task checks, but changed ordinary output with the drafter attached. Fast verification needed 1,293 instead of 1,185 rounds, so generation took 49.650 instead of 46.823 s. [Keeping the original GGUF bases and coefficients](../../benchmarks/experiments/2026-12-29-glimmer-base-aux-qzEM0MIRAC5c.md) avoided rounding and cut wall time from 46.812 to 46.604 s.

[Storing each exact product in 20 bits](../../benchmarks/experiments/2026-12-29-glimmer-exact20-1kWXGJMIp60T.md) saved 333,903,616 bytes across 417 target and 36 draft matrices. A half times a six-bit coefficient needs at most 17 significant bits. The loader checks both products before packing: 16 fraction bits and a four-bit biased exponent, with one code reserved for positive zero. A matrix with any outlier keeps its T16 tiles. Uniform T16 still runs INT8 verification, but never shares a grouped launch with a compact matrix. Forcing eight target and seven draft matrices onto T16 reproduced the expected output on the four canonical prompts in both fast passes and the ordinary pass.

The compact layout won all six alternating passes, 46.854 → 46.368 s and 46.926 → 46.317 s in reverse order. All 42 outputs and 1,185 rounds matched in each comparison. These timings include prefill, not model loading. The code trace measured 21.914 ms in target projections, down from 22.352 ms. Gold scores and all four task results were unchanged.

After integrating the exact readers below, the fast run took 46.224 s for all 42 requests. On [39 matched requests](#compact-fast-verifier-and-uncached-comparison), hipEngine reached **133.45 decode tokens/s** (189.34 canonical, 117.97 held-out), taking 44.739 s versus Citri's 41.887 s. Rounds averaged 32.641 ms against 30.160 ms. The six extra rounds cost 0.181 s at Citri's rate, offset by 0.172 s saved outside decode. Slower rounds account for 2.843 s of the 2.852 s wall gap. On held-out requests alone hipEngine used fewer rounds, 897 versus 900.

### Ordinary and exact verification with a drafter attached

The first compact reader slowed ordinary decode on the same resident weights. [Sharing decoded factors across a wave](../../benchmarks/experiments/2026-12-29-glimmer-product-reader-NaOaUBsi5DGJ.md) fixed it. One row was fastest with four columns per wave. For two to eight rows, eight columns won when the kernel issued both vector loads before evaluating the dot products. All four variants matched the T16 reader bit for bit.

With separate FP32 and compact sessions, ordinary `LLM.generate_detailed` took 49.177 versus 46.674 s for 12 requests (three warm passes over the four canonical prompts). Decode rose from 34.84 to **36.90 tokens/s**. The compact reader won every pass. A separate code trace confirmed 417 one-row projections per step, averaging 21.544 ms in total. These results apply to a `fast` load with the drafter attached, not an ordinary-only load.

The exact verification control on those same weights took 91.438 s versus 97.497 s before compaction (median pass 30.476 versus 32.502 s). All 42 exact sequences and 1,680 verification rounds matched. The fast and exact controls each reproduced their own outputs, not each other's.

### Fuse draft convolution with its consumers

[Grouping the draft projections alone](../../benchmarks/experiments/2026-12-29-glimmer-draft-product-Kxl1eRvd3YrZ.md) won every pass but missed the calibrated 0.30% threshold. The [combined path](../../benchmarks/experiments/2026-12-29-glimmer-conv-norm-pair-S10RfEYP3TIF.md) also prepares INT8 activations directly from the input convolution and adds the output convolution to the residual before normalizing for the next branch. It preserves both BF16 rounding points and the original 256-thread sum order. If any projection needs the BF16 input, the drafter still writes it.

In a ten-way rotation, the previous draft took 46.256 s. [Fusing the input alone](../../benchmarks/experiments/2026-12-29-glimmer-conv-input-6966NRAJVKzp.md) took 46.238 s. [Adding the residual](../../benchmarks/experiments/2026-12-29-glimmer-conv-residual-6mrPc6Rl2IND.md) took 46.192 s, and [including the next normalization](../../benchmarks/experiments/2026-12-29-glimmer-conv-norm-RUq4sC0cWflY.md) took 46.091 s. The complete combination took 45.937 s. The warm HIP trace counted 158 → 113 launches per draft from embedding through selector scoring. The combined schedule removed 45 launches without changing the target graph.

An operator test caught a difference that generated text did not reveal. If the first product and residual were both negative zero, the fused kernel returned negative zero instead of positive zero. Starting the sum at `+0.0f` restored the unfused result.

The corrected kernel won all six alternating passes: 46.295 → 45.959 s, then 46.189 → 45.862 s in reverse order. Both the canonical and held-out sets improved in each comparison. All 42 outputs, 1,185 target rounds and 1,113 drafts matched per arm. The reverse run saved 0.302 ms of decode per draft. Gold scores, 16/16 retrieval answers, all four task results and peak memory were unchanged.

The integrated fast run took 45.874 s. On [39 matched requests](#compact-fast-verifier-and-uncached-comparison), hipEngine reached **134.70 decode tokens/s** (190.94 canonical, 119.10 held-out) versus Citri's 145.19. Wall time was 44.396 vs 41.887 s. Rounds averaged 32.339 vs 30.160 ms. Slower rounds account for 2.497 s of the 2.510 s gap. The six extra rounds cost 0.181 s at Citri's rate, offset by 0.168 s saved outside decode. The two engines generated different text.

On a separate warm 30-round code trace, the affected draft intervals fell from 2.043 to 1.612 ms per draft. The trace includes HIP graph launch gaps, so it overestimates the saving in unprofiled generation. Target projections still took 21.928 ms of GPU time per round. Each draft also needed ten BF16 projections to compute convolution coefficients. Those took 0.514 ms per draft, equivalent to 431 GB/s of weight payload. At 864 GB/s, one read of those weights would take 0.256 ms. That is a lower bound, not a measured speedup.

### Split the draft coefficient projections across eight waves

**The fastest coefficient kernel in the first comparison lost on generation.** [26 waves across paired compute units](../../benchmarks/experiments/2026-12-29-glimmer-coeff-wg26-CzwOQojta0yn.md) reduced the ten projections from 0.515 to 0.398 ms per draft in a warm code trace. But the new FP32 reduction order changed some BF16 coefficients, which changed the proposals. Verification needed 1,191 rounds instead of 1,185 and wall time rose from 45.994 to 46.105 s. All 42 output sequences still matched. [Placement alone](../../benchmarks/experiments/2026-12-29-glimmer-coeff-wg16-JbsmjYqcPIv7.md) preserved the original arithmetic but missed the 0.30% threshold.

[Eight](../../benchmarks/experiments/2026-12-29-glimmer-coeff-cu8-14DkS1D0Zeh4.md) and [thirteen](../../benchmarks/experiments/2026-12-29-glimmer-coeff-cu13-9rMESTKxtsGi.md) waves both divide the 104 chunks of 64 input values evenly. Both beat the original 16 waves on one compute unit. In a second rotation, [eight waves across paired units](../../benchmarks/experiments/2026-12-29-glimmer-coeff-wg8-6PnPXFQxbZDI.md) took 45.605 s against 45.655 s for eight on one unit, [45.728 s for thirteen across paired units](../../benchmarks/experiments/2026-12-29-glimmer-coeff-wg13-e6HcWWEQLdy2.md) and 45.906 s for the original. Of the 0.301 s saved, 0.194 s came from six fewer rounds at the original cost per round. The rest came from faster rounds, partly offset by time outside decode.

The installed eight-wave kernel won every pass: 45.885 → 45.549 s, then 45.904 → 45.631 s in reverse order. It saved one round per pass on the canonical code prompt, the incident report and the SQL copy task. The rate limiter took one more. The 42 output sequences matched in both comparisons.

**The round savings did not generalize, but the kernel speedup did.** On 14 additional prompts, both schedules needed 1,698 rounds. Average decode time per round fell from 32.416 to 32.302 ms and wall time fell from 58.454 to 58.258 s. All 42 outputs matched. To reproduce this set, use the same uncached protocol with the four raw code prompts from `mtpbench-code-general-ja`, the first three English and three Japanese prompts from `quality-gate-general-extra-v1` and the first four from `quality-gate-mixed-extra-v1`. Use only the first user message without repetition or a chat template. The 440 input tokens hash to `7761ee09c5ff8b04eeaaaf52933a90b457b4bfd867e72c303ab21ec72dbda342`.

**hipEngine and Citri now used the same total number of rounds** on the [39 matched requests](#compact-fast-verifier-and-uncached-comparison): 1,140 each. The integrated `fast` route took 44.097 s at **135.79 decode tokens/s** versus Citri's 41.887 s at 145.19. Average round time was 32.247 vs 30.160 ms. The 2.379 s spent on slower rounds, offset by 0.169 s saved outside decode, leaves a 2.210 s wall gap. Outputs differed between engines. The integrated run over all 42 requests took 45.574 s, with unchanged gold scores, retrieval and task results.

### Prepare output projection inputs in the attention merge

One INT8 scale covers 256 values, or two adjacent 128-wide attention heads. The verifier can merge each head's partials, round the attention and gated result to BF16, then write INT8 codes, sums and scales straight to the output projection's workspace. This removes 52 preparation launches from the target tree (582 → 530). Exact verification and projections that need BF16 still use the original output.

**Removing the launches was not enough.** [One wave](../../benchmarks/experiments/2026-12-29-glimmer-gate-int8-w1-XLqP4EIdSsVQ.md) kept both heads in registers but increased wall time from 45.660 to 45.733 s. [Two](../../benchmarks/experiments/2026-12-29-glimmer-gate-int8-w2-Qk8W011a4cfv.md) and [four](../../benchmarks/experiments/2026-12-29-glimmer-gate-int8-w4-A0dvYPps4iJ1.md) waves took 45.624 and 45.536 s. Only [eight waves](../../benchmarks/experiments/2026-12-29-glimmer-gate-int8-w8-lDKtJZtlVAth.md) cleared the 0.30% threshold in this rotation: 45.487 s. Each thread merges one dimension and the first wave quantizes the pair from shared memory. The four schedules produced identical workspace bytes in all 29 operator cases and identical outputs and round counts on all 42 requests.

In warm code traces, GPU time for the merge and preparation fell from 0.503 to 0.434 ms per round. Including launch gaps on HIP graphs made the saving look like 0.299 ms. In unprofiled PM4 generation across the full prompt set, decode time per round fell by 0.143 ms.

The installed change won all six alternating passes: 45.623 → 45.419 s, then 45.609 → 45.410 s in reverse order. The standalone run took 45.424 s. All 42 fast and 42 production outputs matched their respective controls. The gold likelihood, retrieval and task results were unchanged.

On the 39 matched requests, the W7900 ran at **136.31 decode tokens/s** vs Citri's 145.19. Both needed 1,140 rounds. At 32.124 vs 30.160 ms per round, hipEngine took 2.239 s longer in decode but saved 0.173 s outside decode. Total wall time was 43.953 vs 41.887 s, a 4.93% gap. The engines produced different text.

### Combine draft head normalization, rotary and cache writes

The [earlier direct-write trial](../../benchmarks/experiments/2026-12-29-glimmer-directkv-2Fyls4sMWWyc.md) saved copies but still converted the projections to FP32 and back. The new kernel reads BF16, uses the target's FP32 reduction and writes each key and value directly into the cache. The reserved slot moves when the cache slides, but the rotary table index stays absolute. Injecting target features needs no query heads.

| Where the draft uses the kernel | Wall (s) | Decode ms/round |
| --- | ---: | ---: |
| Neither | 45.459 | 32.083 |
| Draft blocks only | 45.302 | 31.951 |
| Feature injection only | 45.349 | 31.988 |
| Both | 45.188 | 31.854 |

The four schedules rotated on the same W7900 and target graph. All 42 outputs, 1,179 rounds and 1,104 drafts matched. A warm HIP trace on code showed 35 → 5 launches between draft QKV and attention. From injection normalization to the next draft embedding, the count fell from 39 to 17, including projections and copies. These intervals exclude the last round's skipped injection.

The combined change won all six confirmation passes. Total wall time fell from 45.548 to 45.227 s and from 45.409 to 45.125 s in reverse order. Median paired gains were 0.673% and 0.623%. All 26 operator cases matched the former cast, rotary and copy sequence byte for byte. A five-layer draft cache test moved the start of a draft from absolute position 7,164 to physical row 3,072. Cache contents and selector results still matched after truncation and replay.

The standalone run took 45.157 s and reduced peak engine allocation by 13,115,520 bytes to 17,527,548,036. Both profiles reproduced all 42 of their control outputs. Gold loss, retrieval and task answers were unchanged.

On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), hipEngine reached **137.31 decode tokens/s** on the W7900, versus 145.19 for unpatched Citri. Both used 1,140 rounds. At 31.891 vs 30.160 ms per round, hipEngine spent 1.973 s more in decode but 0.166 s less outside it. Wall time was 43.693 vs 41.887 s, a 4.31% gap. Outputs differed between engines.

### Skip empty attention blocks

**The shorter prompts benefited most.** Block `b` owns absolute splits `b`, `b + n_blocks`, and so on. If the first split starts beyond the last live key, the block can return before reading the query. The merge must skip the same slots because a previous request may have left valid-looking results there. Windows and branches can remove keys, but cannot extend the absolute end.

On the W7900, each short verification tree used 16 blocks per key/value head. Even allowing 128 generated positions and 16 verification rows on every round, at least 80.89% of the slots were empty on held-out prompts (33–62 input tokens), versus 31.25% on the canonical prompts (512 tokens). These are bounds on slots, not on time saved. Averaged across both orders of the installed comparison, decode fell from 31.840 to 31.273 ms/round on held-out prompts and from 31.897 to 31.655 ms/round on canonical prompts.

| Attention schedule | Wall (s) | Median paired gain |
| --- | ---: | ---: |
| Control at `1fb5e60391` | 45.251 | — |
| [Shorten only the merge scan](../../benchmarks/experiments/2026-12-30-glimmer-live-scan-gXFFpj0U7Rqb.md) | 45.196 | 0.119% |
| [Skip empty writes and reads](../../benchmarks/experiments/2026-12-30-glimmer-live-skip-OahGH29WIAxH.md) | 44.676 | 1.285% |
| [Also specialize for 64 keys per split](../../benchmarks/experiments/2026-12-30-glimmer-live-shift-60M9iVrO9oCU.md) | 44.682 | 1.265% |

The general calculation won all six confirmation passes: 45.210 → 44.579 s and 45.154 → 44.624 s in reverse order. All 42 outputs, 1,179 rounds and 1,029 trees matched. So did 588 checks with stale workspace contents, including 168 replays with shorter histories. A warm HIP trace on code attributed only 0.044 ms/round less busy time to attention and merging in the four-way comparison. That trace does not explain the entire gain on the PM4 workload.

**No clear long-context speedup.** With 64 blocks per head, median request time at 4,096 input tokens was 4.348 → 4.340 s and at 8,192 tokens was 7.207 → 7.214 s. Both differences were below 0.30%. The two tests used repeated mixed-language IDs followed by the canonical code or English prompt, respectively, with a 9,216-token capacity and the same output limit. IDs and round counts matched the control.

Standalone `fast` took 44.569 s with unchanged peak allocation, gold loss, retrieval and task answers. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), **hipEngine took 43.127 s vs 41.887 s for unpatched Citri**, a 2.96% wall gap. Both ran 1,140 rounds. Decode rates were 139.48 and 145.19 tokens/s, respectively. At 31.394 vs 30.160 ms/round, hipEngine spent 1.407 s more in decode and 0.166 s less outside it. The engines produced different text.

### Select reachable proposals without changing their ranking

The [projection metadata](../../benchmarks/experiments/2026-12-30-glimmer-broadcast-lane-lL7uXSXf3ptM.md) trials removed all 16 indirect shuffles from the gate/up loop but lost all three generation passes. The control took 44.604 s, versus 44.673 s with `permlane16`, 44.694 s with [explicit row broadcasts](../../benchmarks/experiments/2026-12-30-glimmer-broadcast-dpp-YcQTQLoMG5ax.md) and 44.704 s with [constant shuffle indices](../../benchmarks/experiments/2026-12-30-glimmer-broadcast-shuffle-tGp78oRaKS1l.md). Keep the original loads.

**The CPU was spending time on edges it never visited.** On the W7900 at `c9356cdf3c`, host timers around 489 warm PM4 trees measured 230 µs per proposal, including 27 µs to build an intermediate candidate batch. This was on code, the held-out English incident and Japanese migration prompts, and the mixed summary. A full draft scores 240 possible predecessor rows. Selection only needs to normalize the root and the next 14 rows it reaches.

| Full-width selector | Wall (s) | Median paired gain |
| --- | ---: | ---: |
| NumPy and Python heap at `7bef50b79c` | 44.616 | — |
| [Native scan after all NumPy normalizations](../../benchmarks/experiments/2026-12-30-glimmer-select-exact-XILpq9bvJQum.md) | 44.492 | 0.284% |
| [GPU scan and 180-byte result](../../benchmarks/experiments/2026-12-30-glimmer-select-device-mpzydUm6z9fq.md) | 44.463 | 0.338% |
| [CPU scan of reachable rows](../../benchmarks/experiments/2026-12-30-glimmer-select-host-WIzZRdH5q10Z.md) | 44.450 | 0.388% |

Both reachable-row versions cleared the 0.30% floor against the control. The difference between them did not. The CPU version reuses the existing edge download and needs no extra GPU launch. It compares cumulative probabilities in FP64. If the top two differ by at most `2^-32` of the larger mass, it discards the partial result and lets the original heap decide the whole tree. A different reduction order can otherwise change a near tie. Calibrated trees still use the heap.

The installed CPU selector won all six passes: 44.600 → 44.368 s and 44.516 → 44.335 s in reverse order. All 368 warmup trees matched the reference in each comparison. None of the 1,104 measured proposals per comparison needed the fallback. All 42 outputs and 1,179 verification rounds matched.

Standalone `fast` took 44.404 s. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), **hipEngine took 42.965 s vs 41.887 s for unpatched Citri**, a 2.58% wall gap. Both ran 1,140 rounds. Decode was 140.12 vs 145.19 tokens/s, or 31.251 vs 30.160 ms/round. Generated text differed.

The aggregate hides a prompt-length effect. On the 12 canonical requests (512 input tokens), hipEngine spent 5.071 s outside decode vs 4.604 s for Citri. On the other 27 requests, it spent 2.268 s vs 2.900 s. These differences include host and first-token costs. They do not isolate prompt projection time.

### Share committed keys across tree rows

**Four rows can share a prefix without sharing branch keys.** A block reads each complete 16-key tile of committed history once. When a tile reaches a branch, each wave instead loads its own ancestors into private slots in shared memory. This preserves the absolute position and reduction order of each key, even when neighboring paths have different lengths. The split and merge still take two launches. Other tree widths and chains keep their earlier schedules.

On the W7900, sharing only the prefix beat gathering every path from a common tile of up to 31 physical rows. None of the three gather schedules cleared the 0.30% wall-time floor. Layer times below are from warm HIP traces on the code prompt. Wall times are from the full PM4 comparison.

| Rows per block and branch handling | Tree attention (µs/layer) | Wall (s) | Median paired gain |
| --- | ---: | ---: | ---: |
| One at `fc7ba2def0` | 31.513 | 44.456 | — |
| [Two, private](../../benchmarks/experiments/2026-12-30-glimmer-shared-private2-jXjeshKZia7m.md) | 27.933 | 44.304 | 0.357% |
| [Four, private](../../benchmarks/experiments/2026-12-30-glimmer-shared-private4-H1qr3198cU9t.md) | 24.852 | 44.176 | 0.630% |
| [Two, gather](../../benchmarks/experiments/2026-12-30-glimmer-shared-gather2-UTQHbeyTPPg1.md) | 30.488 | 44.504 | −0.090% |
| [Four, gather](../../benchmarks/experiments/2026-12-30-glimmer-shared-gather4-I5eJEniWLB3t.md) | 29.232 | 44.451 | 0.026% |
| [Eight, gather](../../benchmarks/experiments/2026-12-30-glimmer-shared-gather8-8tjAaSr2pkyo.md) | 30.958 | 44.497 | −0.091% |

The installed four-row kernel won all six passes against `fc7ba2def0`: 44.497 → 44.138 s and 44.467 → 44.149 s in reverse order. Across both orders, decode fell from 31.513 to 31.320 ms/round on canonical prompts and from 31.192 to 30.874 on held-out prompts. All 42 outputs, 1,179 rounds and 1,029 trees matched. Changing a single leaf affected only that leaf in the replay test. All 392 replays matched the old kernel, including the partial results before the merge.

On the [longer inputs](#skip-empty-attention-blocks), median wall time fell from 4.329 to 4.313 s at 4,096 tokens and from 7.203 to 7.196 s at 8,192. The latter change was below the floor. Two rows decoded faster than four at both lengths, but the median paired wall gains over four were only 0.125% and 0.011% with 129 output tokens.

Standalone `fast` took 44.171 s. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), **hipEngine took 42.732 s vs 41.887 s for unpatched Citri**, a 2.02% wall gap. Both ran 1,140 rounds. Decode was 141.10 vs 145.19 tokens/s, or 31.035 vs 30.160 ms/round. The engines generated different text.

| Matched requests | hipEngine wall (s) | Citri wall (s) | Extra decode (s) | Extra time outside decode (s) |
| --- | ---: | ---: | ---: | ---: |
| 12 canonical | 12.797 | 11.971 | 0.351 | 0.475 |
| 27 held-out | 29.935 | 29.916 | 0.646 | −0.626 |

The short held-out requests are close in total time because hipEngine spends less time outside decode. That advantage disappears on the 512-token inputs. Both draft overhead and prompt processing still matter.

### Queue activation loads in compact prefill

**Loading four pairs of activation fragments together cut 512-token prefill by 6.18% on the W7900.** In the compact FP16 path with more than 128 rows and more than 1,024 output columns, each wave handles two 16-row tiles. Load four successive groups of 16 input columns for both tiles before issuing the matrix instructions. A lane past the last row reads the last valid input and never stores its result. This keeps the loads together without changing the order of accumulation.

Unrolling alone did not help. The compiler still waited between pairs. The four-pair schedule issued 16 vector loads before the first wait. All six schedules ran through [uncached generation](#reproduce-the-uncached-hipengine-workload) in one rotation, with the same PM4 verification graph. The trace column is the median sum of 427 compact projections on the warm code prompt, measured separately with `rocprofv3`. It did not select the winner.

| Schedule | Trace (ms) | Mean 512-token prefill (ms) | Wall (s) | Median paired gain |
| --- | ---: | ---: | ---: | ---: |
| Control at `38e54ea94f` | 375.727 | 425.269 | 44.268 | — |
| [Unroll twice](../../benchmarks/experiments/2026-12-30-glimmer-prefill-unroll2-KS0UR95mfhBS.md) | 375.631 | 427.198 | 44.290 | −0.044% |
| [Unroll four times](../../benchmarks/experiments/2026-12-30-glimmer-prefill-unroll4-vLprfZvVzTdT.md) | 384.898 | 437.203 | 44.416 | −0.334% |
| [Clamp only](../../benchmarks/experiments/2026-12-30-glimmer-prefill-maskless-Dus2Gax2PFX3.md) | 356.566 | 404.513 | 44.026 | 0.545% |
| [Queue two pairs](../../benchmarks/experiments/2026-12-30-glimmer-prefill-queue2-3LvIful0VfAg.md) | 358.789 | 407.885 | 44.056 | 0.474% |
| [Queue four pairs](../../benchmarks/experiments/2026-12-30-glimmer-prefill-queue4-aWAsapAkWdz6.md) | 350.852 | 398.810 | 43.960 | 0.706% |
| [Look ahead one pair](../../benchmarks/experiments/2026-12-30-glimmer-prefill-ahead-S62GDs0ZIe8v.md) | 388.501 | 440.149 | 44.443 | −0.380% |

The installed kernel won all six passes against the control, 44.215 → 43.911 s and 44.111 → 43.809 s in reverse order. Across both orders, mean prefill fell from 422.86 to 396.72 ms on canonical prompts and changed from 85.33 to 85.37 ms on held-out prompts. All 42 outputs, 1,179 rounds and 1,029 trees matched in each comparison. This change speeds up prompt processing, not decode.

Standalone `fast` took 43.886 s. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), **hipEngine took 42.448 s vs 41.887 s for unpatched Citri**, a 1.34% wall gap. Both ran 1,140 rounds. Decode was 141.00 vs 145.19 tokens/s, or 31.057 vs 30.160 ms/round. The engines generated different text.

The canonical gap outside decode fell from 0.475 to 0.160 s. Across all matched requests, hipEngine spent 0.460 s less outside decode but 1.022 s more in decode. The short prompts still offset part of the per-round deficit.

**Keep the existing weight reads.** In a separate rotation against `b96b2520a8`, [fetching the next group early](../../benchmarks/experiments/2026-12-30-glimmer-prefill-next-AzfDLG5WWzBn.md) reduced 512-token prefill from 398.22 to 390.89 ms. It won all three passes, but wall time fell only from 43.934 to 43.858 s. The 0.179% median paired gain missed the 0.30% floor. [Reading codes first](../../benchmarks/experiments/2026-12-30-glimmer-prefill-codefirst-AdUZDbpPV86d.md), [expanding factors first](../../benchmarks/experiments/2026-12-30-glimmer-prefill-factors-5CUJjHj3rWTK.md) and [batching both raw fields](../../benchmarks/experiments/2026-12-30-glimmer-prefill-rawbatch-QtFRi1R8gjjY.md) all did worse. The last schedule issued 12 loads before the first wait instead of six on the four-strip kernel, but its median wall gain was only 0.046%.

### Hand off the verified tree to the drafter

**Keep the existing handoff.** Moving greedy selection into the verification graph and writing BF16 taps in token order removed the separate tap conversion and concatenation. The fastest variant also chose the winning branch on the GPU, compacted its keys, values and taps, and returned the leaf and next token through mapped host memory. It saved 39.3 µs per tree in W7900 decode. The full workload needed 127.6 µs per tree to clear the 0.30% wall-time floor.

| Tree result and tap handoff | Head to next injection (µs) | Wall (s) | Median paired gain |
| --- | ---: | ---: | ---: |
| Control at `db756ac5e7` | 269.0 | 43.908 | — |
| [Copy selected taps to the drafter](../../benchmarks/experiments/2026-12-30-glimmer-terminal-staged-hE5Xnpwi34lS.md) | 240.9 | 43.879 | 0.077% |
| [Borrow target taps](../../benchmarks/experiments/2026-12-30-glimmer-terminal-borrow-lLMIK9PqTExG.md) | 228.6 | 43.879 | 0.073% |
| [Borrow taps and map the picks](../../benchmarks/experiments/2026-12-30-glimmer-terminal-mapped-jDceJWILw5s2.md) | 203.4 | 43.869 | 0.092% |
| [Compact in the graph and copy the result](../../benchmarks/experiments/2026-12-30-glimmer-terminal-commit-zjr2yCJdeiYq.md) | 223.0 | 43.867 | 0.090% |
| [Compact in the graph and map the result](../../benchmarks/experiments/2026-12-30-glimmer-terminal-mappedcommit-DCcxrRMLCfiX.md) | 191.2 | 43.863 | 0.102% |

The handoff column averages 26 transitions on the warm code prompt under HIP graph tracing. The wall column covers the full PM4 rotation. The 77.8 µs reduction in the trace did not carry over in full. All five variants matched the 42 outputs, 1,179 rounds and 1,029 trees. Separate tests compared accepted cache rows and taps against chain verification at four prefix lengths, including noncontiguous paths and ambiguous siblings.

### Read adjacent compact weight words together

**Keep the current layout.** Grouping words along the input dimension reduced the INT8 kernel's weight loads from 32 per lane to 16 or eight. It did not reduce the bytes read. On the warm W7900 code trace, target projections took 21.858 ms/round at `4b7f291014`, 21.838 with pairs and 21.861 with groups of four.

Each layout ran against its own control in two `fast` sessions with the drafter attached. Both won all three speculative passes but missed the 0.30% threshold. Ordinary decode needs adjacent output columns instead: the compiler replaced one vector read with four scalar reads. All speculative and ordinary outputs matched their respective controls.

| Words per column | Speculative wall (s) | Median paired gain | Ordinary decode (ms/token) |
| --- | ---: | ---: | ---: |
| [Two](../../benchmarks/experiments/2026-12-30-glimmer-code-pair-snjeNbFTPJTs.md) | 43.778 → 43.722 | 0.131% | 27.053 → 27.225 |
| [Four](../../benchmarks/experiments/2026-12-30-glimmer-code-quad-m9h50HlJuwbu.md) | 43.914 → 43.802 | 0.239% | 27.049 → 27.923 |

### Select draft candidates from BF16 logits

**No selector alone cleared the 0.30% wall-time floor.** The fastest full run split each vocabulary row into chunks of 8,192, selected the best 16 entries per chunk directly from BF16 and merged those lists. Equal scores keep the original thread order, then token index. This avoided the full FP32 conversion without changing any of the 42 outputs or 1,179 rounds.

| Entries per chunk | Selector projection | Draft head end to edge scores (µs) | Wall (s) | Median paired gain |
| --- | --- | ---: | ---: | ---: |
| Control at `2163293d29` | Separate | 224.3 | 43.999 | — |
| [4,096](../../benchmarks/experiments/2026-12-30-glimmer-candidates-t16-RkqSbtbh5Oee.md) | Separate | 125.6 | 43.906 | 0.205% |
| [4,096](../../benchmarks/experiments/2026-12-30-glimmer-candidates-p16-OFNWTWdTvDVV.md) | Concurrent | 111.3 | 43.908 | 0.191% |
| [8,192](../../benchmarks/experiments/2026-12-30-glimmer-candidates-t32-XyvRI32ACJWN.md) | Separate | 123.0 | 43.903 | 0.213% |
| [8,192](../../benchmarks/experiments/2026-12-30-glimmer-candidates-p32-ENy9H342pd2h.md) | Concurrent | 110.4 | 43.903 | 0.205% |
| [16,384](../../benchmarks/experiments/2026-12-30-glimmer-candidates-t64-OG9UZu30mTWL.md) | Separate | 137.4 | 43.917 | 0.200% |
| [16,384](../../benchmarks/experiments/2026-12-30-glimmer-candidates-p64-qMAYS3zsLKMy.md) | Concurrent | 122.5 | 43.911 | 0.198% |

Running the selector projection alongside the scan saved another 12.6 µs at 8,192 entries in the warm HIP code trace, but did not improve full PM4 requests. The simpler separate projection saved 83.5 µs per draft in decode across both prompt sets. The full workload needed 119.2 µs per draft. All six variants won all three passes, so we tested the separate 8,192-entry scan alongside batched draft cache updates.

### Batch generated draft cache updates

**The two changes together cleared the 0.30% floor.** After verification, all five draft layers read the same normalized features. Project their ten key and value matrices in one launch, writing values directly into reserved cache rows. A second launch normalizes and rotates the keys. Only the rotary tables use absolute positions after a cache slide. If any matrix needs a different reader, use the original per-layer path for the whole update. A failed launch must finish outstanding writes before the verifier can reuse its buffers. It must not advance the context.

We rotated four schedules on the W7900 using the [uncached workload](#reproduce-the-uncached-hipengine-workload) and one PM4 target graph. The scan reads unscaled, uncapped BF16 logits for tree proposals only. It stores partial winners in the unused FP32 logit buffer. The prompt and other logit consumers keep their previous paths.

| Draft schedule | Full wall (s) | Median pass (s) | Median paired gain |
| --- | ---: | ---: | ---: |
| Control at `d1f0dc5441` | 43.977 | 14.676 | — |
| [BF16 candidate scan](../../benchmarks/experiments/2026-12-30-glimmer-draft-kv-t32-fmDfyNOhTHZT.md) | 43.876 | 14.639 | 0.254% |
| [Batched cache update](../../benchmarks/experiments/2026-12-30-glimmer-draft-kv-batch-DynQ5eTL2Ciy.md) | 43.892 | 14.642 | 0.199% |
| [Both](../../benchmarks/experiments/2026-12-30-glimmer-draft-kv-both-N0g8PTgShkpx.md) | 43.803 | 14.612 | 0.424% |

The installed pair won all six passes against the control: 43.794 → 43.626 s, then 43.857 → 43.682 s in reverse order. The 42 outputs, 1,179 rounds and 1,029 trees matched. In separate warm HIP traces on code, the span from the first cache projection to the last key write fell from 186.5 to 69.4 µs. From the end of the draft head to the end of edge scoring it fell from 224.6 to 122.0 µs. Those intervals occur at different rates. Unprofiled PM4 decode saved 143.6 µs per round across both orders.

Standalone `fast` took 43.733 s. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), **hipEngine took 42.298 s vs 41.887 s for unpatched Citri**, a 0.98% wall gap. Both used 1,140 rounds. Decode was 141.62 vs 145.19 tokens/s, or 30.920 vs 30.160 ms/round. The engines generated different text.

| Matched requests | hipEngine wall (s) | Citri wall (s) | hipEngine rounds | Citri rounds |
| --- | ---: | ---: | ---: | ---: |
| 12 canonical | 12.459 | 11.971 | 246 | 240 |
| 27 held-out | 29.838 | 29.916 | 894 | 900 |

hipEngine saved 0.455 s outside decode but spent 0.866 s more in decode. That explains why the smaller wall gap does not mean the engines decode equally fast.

### Integrate the shared draft policy

Merge `a8b925d7dd` brings `15a165ab6` into the `337a3cfc84` verifier. **The merge preserved Glimmer speed and output.** On `epyc` W7900, we rotated three versions of the Glimmer cycle in the same resident session using the [uncached workload](#reproduce-the-uncached-hipengine-workload). All used the merged kernels. The control used the pre-merge lookup. The second used the shared policy as written for other models. The third let a short match replace the block Glimmer had already chosen. Every arm matched the pre-merge output IDs for its arithmetic. This comparison does not time the entire upstream checkout.

| Verification | Policy | Full wall (s) | Rounds | Draft calls | Copy checks | Accepted copies (tokens) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | Previous | 43.818 | 1,179 | 1,104 | 63 | 768 |
| INT8 | Shared, short limit 4 | 43.915 | 1,179 | 1,128 | 39 | 465 |
| INT8 | Shared, planned depth | 43.824 | 1,179 | 1,104 | 63 | 768 |
| Exact | Previous | 90.827 | 1,680 | 1,548 | 132 | 759 |
| Exact | Shared, short limit 4 | 91.011 | 1,641 | 1,572 | 69 | 630 |
| Exact | Shared, planned depth | 90.966 | 1,641 | 1,545 | 96 | 801 |

The four-token limit prevented copies from replacing longer drafts. With the planned depth, the INT8 path used 1,029 PM4 tree launches and 150 HIP chain launches without fallback. The exact path made fewer rounds than before, but did not finish faster. Both wall changes relative to the previous policy were below the 0.30% timing floor. The server now gets per-request draft counts alongside graph telemetry. A tree hit past a stop or output limit is not an accepted output token.

On the 39 matched requests the integrated INT8 path took 42.387 s versus 41.887 s for Citri. Both took 1,140 rounds. Decode was **141.55 vs 145.19 tokens/s**, or 30.935 vs 30.160 ms/round. This is a new hipEngine measurement against the same Citri run, not a new XTX or gfx1151 result.

### Reserve verification rows before drafting

Glimmer checks one request at a time. `13903cc4c2` respects an explicit depth for both neural and copied proposals. Only automatic depth can spend unused capacity on siblings. The fixed-depth live test repeats the same request with four candidates. Glimmer retains its sixteen-row INT8 tile rather than borrowing the 8060S batch cost model or the eight-query window kernel.

Qwen4 shares rows across requests. `42bf81c8d3` counts roots after finished peers leave and skips proposals that cannot win a row. On the [16-request W7900 workload](../../benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md), each drafter made 1,197 calls on full passes before the change and none after. Neither version checked a proposal on those passes. Median wall fell from 9.261 to 6.794 s for DFlash2 and from 8.687 to 6.664 s for MTP. Arrival order and some outputs varied. Separate fixed-schedule runs matched output IDs, checked and accepted counts, and committed rows, including after slot reuse. These gains are against the old fixed-depth scheduler, not against plain decoding or automatic depth.

### Recheck the merged Glimmer baseline

On the W7900, the [uncached workload](#reproduce-the-uncached-hipengine-workload) took **43.796 s** with `fast` and **91.028 s** with the exact verifier. The corresponding median passes took 14.587 and 30.323 s. IDs and schedules matched the integrated policy on all warmup and timed requests. Peak tracked allocation was 17,527,548,036 bytes.

On the 39 matched requests, `fast` took **42.356 s vs 41.887 s for Citri** (1.12% longer). The engines used 1,140 rounds each but produced different text. hipEngine spent 0.927 s more in decode and 0.458 s less outside decode. Decode was 141.38 vs 145.19 tokens/s, or 30.974 vs 30.160 ms/round. Citri is the same unpatched W7900 control as above.

**Keep division in INT8 preparation.** A plain reciprocal changed 6,960 rounded codes. A [corrected quotient](../../benchmarks/experiments/2026-12-30-glimmer-reciprocal-85T13P8l6fzN.md) and a [two-term scale](../../benchmarks/experiments/2026-12-30-glimmer-scale-pair-EFlpL5mcxBhD.md) both matched the original after retaining division for waves with nonfinite inputs. Neither was faster: 43.786 → 43.900 and 43.887 s. The warm code trace put the original preparation kernels at 1.721 ms/round, including 1.006 ms in normalization. At this baseline, a uniform saving of about 0.111 ms/round would clear the 0.30% timing floor.

**Keep the full draft vocabulary over the [shared prefix](../../benchmarks/experiments/2026-12-30-glimmer-draft-prefix-6CqpHbD6q9Wu.md).** The rule qualified 136 of 368 neural calls in a control pass. Scoring 98,304 of 202,048 rows on eligible calls cut decode time per round from 30.901 to 30.700 ms but added 39 rounds. All 42 outputs matched. Wall rose from 43.836 to 44.797 s, including 31.324 → 31.979 s on held-out prompts. Glimmer's control tokens start at 200,000, outside this prefix.

### Draft vocabulary with control tokens

**Retaining message markers was not enough.** We kept the target head intact and skipped groups of 256 draft rows. Omitted rows received negative infinity, preserving token IDs, tie order and codebook addresses. The first three variants used `common_tokens`. The last three used `MTPDraftVocabulary.fits`, which allows repeated rare tokens once the request has seen them. Each kept the control and role tokens plus up to 1,024 other tokens from that request.

| Scored rows | Reduced heads | Rounds | Wall (s) | Held-out wall (s) |
| --- | ---: | ---: | ---: | ---: |
| Full | 0 | 1,179 | 43.849 | 31.325 |
| [98,304 + controls](../../benchmarks/experiments/2026-12-30-glimmer-pages-markers-N1xPzNGr3qV6.md) | 429 | 1,215 | 44.756 | 31.916 |
| [Also roles](../../benchmarks/experiments/2026-12-30-glimmer-pages-roles-PR52Gpf4RUxh.md) | 429 | 1,206 | 44.480 | 31.645 |
| [Also committed tokens](../../benchmarks/experiments/2026-12-30-glimmer-pages-prior-ZYk1dXJyCfWi.md) | 423 | 1,197 | 44.232 | 31.386 |
| [Same rows, recent misses](../../benchmarks/experiments/2026-12-30-glimmer-pages-seen-T6jd0UsIxhqB.md) | 708 | 1,206 | 44.353 | 31.567 |
| [131,072 + extras](../../benchmarks/experiments/2026-12-30-glimmer-pages-half-Hw0ltU5hLTCx.md) | 825 | 1,212 | 44.608 | 31.785 |
| [147,456 + extras](../../benchmarks/experiments/2026-12-30-glimmer-pages-wide-0s07DOl6FyRT.md) | 984 | 1,206 | 44.451 | 31.604 |

All six variants lost all three passes in the W7900 rotation. All returned the original output IDs. Even the closest added 18 rounds and took longer on the held-out set. Keep the full head.

### Synchronization inside normalization

**Fewer barriers helped the profiled kernel but not generation.** In the warm W7900 HIP trace on code, 104 normalization calls per round feed the next projections. The handoff below runs from the start of normalization to the start of its consumer. These are separate measurements from the unprofiled PM4 requests.

| Reduction and staging | Barriers | Busy (ms/round) | Handoff (ms/round) | PM4 wall (s) |
| --- | ---: | ---: | ---: | ---: |
| Shared sum buffer | 6 | 1.023 | 1.489 | 43.859 |
| [Separate sum buffers](../../benchmarks/experiments/2026-12-30-glimmer-norm-banks-jutO4ngUMGRc.md) | 5 | 0.975 | 1.439 | 43.860 |
| [Stage residuals before the second sum](../../benchmarks/experiments/2026-12-30-glimmer-norm-early-DzgEDcZ8ryPN.md) | 4 | 0.972 | 1.435 | 43.870 |
| [Repeat the final sum in each wave](../../benchmarks/experiments/2026-12-30-glimmer-norm-waves-e8WhqchSnkrn.md) | 2 | 0.972 | 1.435 | 43.862 |

Even if the largest traced handoff saving carried over, 0.055 ms/round would be below the 0.111 ms needed to clear the timing floor. In the PM4 rotation none of the variants reduced total decode time. All matched the original residuals and INT8 buffers across 103 shapes, then reproduced all 42 outputs and 1,179 rounds.

[Lane exchanges in the INT8 writer](../../benchmarks/experiments/2026-12-30-glimmer-lanes-group-2JXaLCRHfwNz.md) won three passes, but the median paired gain was only 0.145%. Changing [normalization alone](../../benchmarks/experiments/2026-12-30-glimmer-lanes-norm-c0qQm3mTEtbf.md) lost all three. [Combining both](../../benchmarks/experiments/2026-12-30-glimmer-lanes-both-5utqkhKjr0Kg.md) cut preparation time from 1.746 to 1.674 ms/round in the HIP trace, but improved PM4 wall time by only 0.162%. Keep the existing reductions.

### Second shared drafting merge

**The second merge preserved speed and output.** `c64280589a` includes upstream through `79cbb4634c`. On the [uncached W7900 workload](#reproduce-the-uncached-hipengine-workload), `fast` took 43.809 s before the merge and 43.743 s after. `production` took 91.085 and 90.976 s. Both changes were below the 0.30% timing floor. All 112 warmup and measured calls matched their pre-merge output IDs, routes and verification schedules. Peak tracked allocation stayed at 17,527,548,036 bytes.

| Matched requests | hipEngine `fast` wall (s) | Citri wall (s) | hipEngine rounds | Citri rounds | Extra decode (s) | Extra time outside decode (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 canonical | 12.451 | 11.971 | 246 | 240 | 0.321 | 0.159 |
| 27 held-out | 29.856 | 29.916 | 894 | 900 | 0.560 | −0.619 |
| 39 combined | 42.308 | 41.887 | 1,140 | 1,140 | 0.881 | −0.460 |

On those 39 requests, hipEngine took **1.00% longer** than the [same unpatched Citri control](#compact-fast-verifier-and-uncached-comparison). Decode ran at 141.56 vs 145.19 tokens/s, or 30.933 vs 30.160 ms/round. The engines produced different text. At the same round count and time outside decode, saving 0.369 ms/round would close the wall gap. Matching decode alone would require 0.773 ms/round.

### Queue activation loads in compact verification

**Keep all sixteen activation fragments in flight.** The [prefill improvement](#queue-activation-loads-in-compact-prefill) did not transfer to INT8 verification. We issued all packed weight reads but loaded fewer activations before the first matrix operation. Every four operations the wave requested the next four fragments. Even with more waves able to run concurrently, each alternative lost all three passes on the W7900.

| Initial fragments | Compiler vector registers | Target projections (ms/round) | PM4 wall (s) | Held-out wall (s) |
| --- | ---: | ---: | ---: | ---: |
| 16 at `c64280589a` | 147–149 | 21.866 | 43.855 | 31.336 |
| [4](../../benchmarks/experiments/2026-12-30-glimmer-fragments-4-QqFG1tFrRMyn.md) | 99–101 | 22.207 | 44.580 | 31.909 |
| [8](../../benchmarks/experiments/2026-12-30-glimmer-fragments-8-TETMWCxw47nC.md) | 115–117 | 22.004 | 44.283 | 31.675 |
| [12](../../benchmarks/experiments/2026-12-30-glimmer-fragments-12-vLbhvgbWb1tV.md) | 131–133 | 21.865 | 43.974 | 31.430 |

Projection times come from separate warm HIP traces of the code prompt. The four-fragment gate/up kernel waited for all pending loads after each refill. No variant spilled registers. Each passed the FP64 checks, matched the 42 timed outputs and used 1,179 rounds.

### Share fewer rows on the full attention grid

**[Two rows per block](../../benchmarks/experiments/2026-12-30-glimmer-long-tree-o3ssxzVm2pxv.md) beat four on all 24 long requests** with the installed `fast` kernel on `epyc` W7900. This comparison used 513 output tokens rather than the [earlier 129](#share-committed-keys-across-tree-rows). The improvement came from decode. Prefill time changed by less than 0.003 s per run order.

| PM4 order | Four rows, median pass (s) | Two rows, median pass (s) | Median paired gain | Decode ms/round, four → two |
| --- | ---: | ---: | ---: | ---: |
| Alternating | 34.139 | 33.974 | 0.477% | 36.048 → 35.733 |
| Reversed | 34.152 | 33.992 | 0.476% | 36.057 → 35.739 |

Each arm took 1,533 rounds per order, including 1,464 tree launches. Output IDs, draft and copy counts, and peak tracked allocation matched. The choice depends on the captured grid, not the session's maximum length. A 16-row tree uses four rows per block on short grids and two on the full 64-block grid. The session switches to the full grid when a step starts beyond 2,048 tokens and retains it for subsequent requests. Chains and other tree widths are unchanged.

On a request that crossed the boundary, the captured PM4 tree changed from 128 threads per block at position 2,041 to 64 at position 2,050. Replaying the short workload after a 3,072-token prompt gave 43.837 s with four rows and 43.851 s with two. All three passes were slightly slower, but the median paired loss was only 0.029%. Gold scores over 10,335 tokens, 16/16 retrieval answers, all four task answers and the replay checks matched the prior verifier.

To repeat the long comparison, use the [uncached setup](#reproduce-the-uncached-hipengine-workload) with context 9,216 and PM4 tree submission. In order, end the 4,096- and 8,192-token inputs with `code` and `general_en`, filling their prefixes with repeated `mixed_ja_en` IDs. End the 3,072- and 5,120-token inputs with `heldout_general_en_incident` and `heldout_general_ja_migration`, filling their prefixes by cycling through the four canonical ID arrays. Truncate only the filler. The concatenated input ID digest is `b98fcc0e68a298f4e34d487a6e16273b4e1b459441ae79f9bc79669e99759878`. Warm each arm once per input, time three passes and repeat in reverse order.

The standard 129-output workload measured 43.756 s before and 43.681 s after, below the 0.30% threshold for claiming a gain. The [39 matched requests](#compact-fast-verifier-and-uncached-comparison) took 42.247 s vs Citri's 41.887 s, at 141.82 vs 145.19 decode tokens/s. Both engines took 1,140 rounds but generated different text. This is a short-input comparison, not a long-context Citri result.

### Schedule mixed attention projections

**Keep the wide and narrow matrices in one 16-wave launch.** On the W7900, assigning one wide tile instead of two to each block increased the target grid from 288 to 544 blocks. Neither way of preserving the sixteen narrow partials beat the 0.30% timing floor. Launching K/V separately cost both kernel time and an extra launch per layer.

| Schedule | Target (ms/round) | Draft (ms/round) | PM4 wall (s) | Median paired gain |
| --- | ---: | ---: | ---: | ---: |
| Paired wide tiles at `e35961e5a2` | 2.706 | 0.193 | 43.740 | — |
| [Two passes on narrow tiles](../../benchmarks/experiments/2026-12-30-glimmer-mixed-thin-xAhNaU8fe021.md) | 2.714 | 0.186 | 43.722 | 0.033% |
| [Two accumulators per wave](../../benchmarks/experiments/2026-12-30-glimmer-mixed-dual-J6fcfX0rDkF9.md) | 2.707 | 0.188 | 43.740 | 0.005% |
| [Separate launches](../../benchmarks/experiments/2026-12-30-glimmer-mixed-separate-KugBLcJTKLWD.md) | 2.914 | 0.214 | 44.083 | −0.773% |

The stage times cover only the grouped projections in warm HIP traces of `code`. PM4 wall covers the [uncached generation workload](#reproduce-the-uncached-hipengine-workload), rotating which schedule ran first. All four reproduced the same output IDs and verification schedules with no fallback. The separate launches increased the target graph from 530 to 582 nodes.

### Preserve the reduction order when splitting attention outputs

**Keep eight waves for the 4,096-column input.** The [earlier sixteen-wave trial](#output-projections-and-exact-weight-factors) changed the sums and needed more rounds. Three new alternatives preserved both the fused multiply-add within each pair of groups and the order of the eight partial sums. They reproduced all 42 outputs in 1,179 rounds, but none won a generation pass on the W7900.

| Schedule | Target output projection (ms/round) | Draft output projection (ms/round) | PM4 wall (s) | Median paired gain |
| --- | ---: | ---: | ---: | ---: |
| Eight waves at `1b4c84dfdf` | 1.628 | 0.137 | 43.765 | — |
| [Two four-wave blocks, then reduce](../../benchmarks/experiments/2026-12-30-glimmer-ordered-blocks-h7eG53rnWWzH.md) | 1.935 | 0.167 | 44.470 | −1.568% |
| [Pair during reduction](../../benchmarks/experiments/2026-12-30-glimmer-ordered-pairs-s1B8v1La2M0V.md) | 1.619 | 0.133 | 43.808 | −0.095% |
| [Pair before reduction](../../benchmarks/experiments/2026-12-30-glimmer-ordered-handoff-vjWnLbTj8kSH.md) | 1.593 | 0.129 | 43.817 | −0.108% |

Two blocks could not simply add their subtotals. The first could store its sum, but the second had to store four separate partials. This added 221.512 MB of logical reads and writes per target round, not measured memory traffic. The target projection alone took 1.787 ms in the warm HIP `code` trace, before the 0.148 ms reduction. Both single-block alternatives improved trace time slightly but not [full generation](#reproduce-the-uncached-hipengine-workload).

### Normalize and rotate each 128-element head in one wave

**Prefill accounted for 89% of the wall time saved** across both W7900 confirmation runs. The [installed kernel](../../benchmarks/experiments/2026-12-30-glimmer-rotary-both-BydNWHjfUUbx.md) won all six passes on the [uncached workload](#reproduce-the-uncached-hipengine-workload). Each lane holds two rotary pairs. It adds the squares at strides 64 and 32 before exchanging partials with other lanes. This preserves the 256-thread reduction order without shared memory or a block barrier. Other head sizes and the batched draft key writer retain the original reduction.

| PM4 order | Original wall (s) | One wave (s) | Median paired gain | Prefill saved (s) | Decode saved (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating | 43.795 | 43.646 | 0.359% | 0.133 | 0.015 |
| Reversed | 43.672 | 43.536 | 0.298% | 0.120 | 0.015 |

The first run cleared the 0.30% floor and the reverse run cleared the 0.15% confirmation threshold. In the initial rotation, [target only](../../benchmarks/experiments/2026-12-30-glimmer-rotary-target-vSPInWXUhvRo.md) gained 0.431%, target and draft gained 0.489%, and [four heads per block](../../benchmarks/experiments/2026-12-30-glimmer-rotary-packed-uZ81MXJAwlnq.md) gained 0.283%. The difference between the first two does not establish a separate draft gain.

In warm HIP traces of `code`, target normalization, rotation and cache writes fell from 3.879 to 0.788 ms for the 512-token prefill and from 0.315 to 0.223 ms per decode round. The corresponding draft work rose from 0.028 to 0.031 ms per round. **The paired PM4 runs saved only 0.013 ms per round in decode.** They reproduced every output and verification schedule, including 1,179 rounds per arm per order. Peak tracked allocation remained 17,527,548,036 bytes.

Standalone `fast` took 43.579 s. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), hipEngine took 42.147 s vs Citri's 41.887 s (0.62% longer), at 141.84 vs 145.19 decode tokens/s. Both took 1,140 rounds but generated different text. Holding round count and prefill fixed, closing the wall gap would require 0.228 ms less per round. Matching decode alone would require 0.712 ms.

### Compare draft paths before the outputs diverge

**The Japanese round counts do not isolate a tree-selection problem.** On `general_ja`, hipEngine took 24 rounds and Citri took 15. They emitted the same first 28 token IDs. Both started neural drafts at offsets 0, 10 and 24 within that prefix. They accepted 9, 3 and 2 common tokens vs Citri's 9, 4 and 1. After the split, 17 of the next 98 overlapping four-token sequences in hipEngine's output also occurred in the prompt, vs 83 for Citri. The engines were completing different text with different amounts of repetition.

Across [13 equal-length inputs](../../benchmarks/experiments/2026-12-30-glimmer-paths-pOKTp5l3E5Dp.md), each engine took 380 rounds per pass. Only `mixed_ja_en` had identical output IDs throughout. At 76 round starts, the generated prefixes were identical. hipEngine copied at three of them. For the other 73, compare paths by token sequence from the root, not by row number. Each engine proposed 1,095 paths, of which 690 were common. The engines accepted 281 vs 284 tokens before divergence. This comparison excludes unaligned starts and cannot predict round counts under a different policy.

In hipEngine's own 360 neural rounds, eight accepted the full block and six ended at the output cap. Of the remaining 346 corrections, 145 were absent from the 16 candidate IDs at that depth. Another 201 were available but not selected under the accepted parent. Reordering candidates cannot recover absent IDs. Adding a branch also displaces another path from the fixed budget. Keep the current policy rather than tuning it to a single Japanese completion.

### Measure the cost of extra target launches

**Do not multiply the gap between profiled and unprofiled runs by the fraction of launches removed.** On `epyc` W7900 at `3f9c29e459`, [adding a single empty wave](../../benchmarks/experiments/2026-12-30-glimmer-dispatch-NBW5QjJMnZlA.md) before attention in every layer cost 0.082 ms per PM4 tree. Adding two per layer cost 0.096 ms relative to the same control, not twice as much.

The control, 52-extra and 104-extra graphs had identical original dispatches. Device timestamps covered each verification on `code` and `heldout_general_ja_migration`, with one warm pass and six rotated passes of 74 trees per arm. The figures are medians of paired differences in mean tree time. At the [installed workload's](#normalize-and-rotate-each-128-element-head-in-one-wave) 1,029 tree launches, a tree-only improvement would need about 0.127 ms per tree to meet the 0.30% wall-time threshold. Adding empty launches does not measure the savings from removing real ones. Test fusions for reductions in computation and memory traffic as well.

### Distribute value-cache writes across heads

**Both per-head copies won all three generation passes, but neither cleared the 0.30% floor.** At `3f9c29e459`, one wave copied the whole value row in eight iterations on the target and 32 on the draft. For 128-element heads, a wave per head needs only four 16-bit transfers per lane. Both variants removed the loop without changing the cache slots or the order of normalization.

| Value writer | Target (ms/round) | Draft (ms/round) | PM4 wall (s) | Median paired gain |
| --- | ---: | ---: | ---: | ---: |
| One wave per row | 0.224 | 0.030 | 43.622 | — |
| [Use the key wave](../../benchmarks/experiments/2026-12-30-glimmer-value-keys-2ZFFFWc2qznC.md) | 0.190 | 0.014 | 43.515 | 0.250% |
| [Separate wave per value head](../../benchmarks/experiments/2026-12-30-glimmer-value-values-023Al7HALiOV.md) | 0.194 | 0.013 | 43.523 | 0.218% |

Stage times include normalization, rotary and cache writes from warm HIP `code` traces. The [W7900 generation runs](#reproduce-the-uncached-hipengine-workload) reproduced all 42 timed outputs and 1,179 rounds per arm. With the key wave, decode saved 0.083 ms per round. The compiled kernel waited for the value loads before loading the key.

A second rotation on the same W7900 replaced the four striped transfers with one 64-bit transfer per lane. Against 43.620 s for the original row writer, [copying before normalization](../../benchmarks/experiments/2026-12-30-glimmer-value-wide-88QP3ILZHazK.md) took 43.512 s (0.256% paired gain). [Delaying the store](../../benchmarks/experiments/2026-12-30-glimmer-value-delayed-CpSMSLSeApql.md) removed the wait before loading the key but took 43.521 s (0.231%). Both variants passed 296 operator cases, including value pointers shifted by two, four and six bytes. Neither met the timing floor. Keep the row writer.

### Mark packed weights for streaming reads

**Keep ordinary cache behavior for both broad policies.** On `epyc` W7900, the compiler emitted `slc dlc` on the selected 32-bit weight loads. The source left activation and scale reads alone. The compiled kernels also differed in instruction scheduling, so these timings do not isolate cache misses.

| Streaming reads | Target projections (ms/round) | Gate/up alone (ms/round) | PM4 wall (s) | Median paired gain |
| --- | ---: | ---: | ---: | ---: |
| None at `50a0072249` | 21.784 | 10.862 | 43.583 | — |
| [All full compact tiles](../../benchmarks/experiments/2026-12-30-glimmer-cache-stream-NWqu7xDUMH7h.md) | 22.158 | 11.350 | 43.556 | 0.063% |
| [Gate/up alone](../../benchmarks/experiments/2026-12-30-glimmer-cache-gate-KLw09bDdlvAI.md) | 21.894 | 10.811 | 43.546 | 0.076% |

Neither [generation run](#reproduce-the-uncached-hipengine-workload) cleared the 0.30% floor. The warm HIP `code` trace showed opposing effects. With streaming reads across all full compact tiles, the target kernels from the grouped attention projections up to but excluding gate/up took 6.284 instead of 6.671 ms per round. Gate/up itself took 0.488 ms longer. This suggests testing the attention projections separately, not adding the apparent gains from individual kernels.

### Quantize aligned SwiGLU tiles

**Removing 52 launches did not speed up generation.** Unlike the [earlier direct quantizer](../../benchmarks/experiments/2026-12-29-glimmer-swiglu-stats-WebASWRL1twF.md), both W7900 trials kept all 1,248 projection blocks per layer. Each block wrote 16 columns of rounded products for every row. The last of 16 blocks to finish a group could quantize it without making the others wait.

| Target handoff | Graph nodes | Gate/up and quantization (ms/round) | PM4 wall (s) | Median paired gain |
| --- | ---: | ---: | ---: | ---: |
| Separate quantizer at `2f662752b9` | 530 | 11.056 | 43.551 | — |
| [Pass tile maxima to the quantizer](../../benchmarks/experiments/2026-12-30-glimmer-aligned-maxima-VsZrmNycjv5b.md) | 530 | 11.087 | 43.603 | −0.117% |
| [Quantize in the last block](../../benchmarks/experiments/2026-12-30-glimmer-aligned-finisher-BY9AwtzQ56n7.md) | 478 | 11.118 | 43.549 | 0.013% |

The warm HIP `code` trace measured 0.170 ms less elapsed time per round from the start of gate/up to the start of the down projection with the last block, despite 0.062 ms more kernel time. That saving did not carry over to the [unprofiled PM4 run](#reproduce-the-uncached-hipengine-workload). All arms reproduced the same 42 outputs and 1,179 rounds. Keep the separate quantizer.

### Merge short tree attention splits

**Staging up to four live splits helped on short inputs, but not enough to change the default.** On `epyc` W7900 at `22c6706eac`, the held-out trees used one to four splits and the canonical trees used nine to eleven. The [bounded merge](../../benchmarks/experiments/2026-12-30-glimmer-merge-bounded-C4qOrNIqr3l3.md) loaded the short rows once and kept the two scans for longer rows. It preserved the order of both reductions. Held-out decode took 28.594 instead of 28.663 s. The [full PM4 comparison](#reproduce-the-uncached-hipengine-workload) went from 43.584 to 43.528 s, a median paired gain of 0.141% against a 0.30% floor.

[Letting the last active split finish the merge](../../benchmarks/experiments/2026-12-30-glimmer-merge-finisher-AQfGSXybOrVs.md) removed 52 launches but left only eight blocks to merge the results instead of 256. On the warm HIP `code` trace, tree attention and merge time rose from 1.530 to 4.892 ms per round, averaged over all rounds. PM4 generation took 45.542 s. Both alternatives reproduced all 42 outputs, including after reusing the graph for shorter inputs. Keep the separate merge.

### Stream only the attention weights

**Keep streaming reads for both attention projections in `fast`.** Unlike the [all-tile test](#mark-packed-weights-for-streaming-reads), the W7900 trial at `b9b5395e15` left the draft, gate/up, down projection and vocabulary head on ordinary loads. Only the packed weight reads changed. The captured graphs had the same 530 nodes, arguments and grids.

| Streaming reads | Attention through normalization (ms/round) | Gate/up (ms/round) | PM4 wall (s) | Median paired gain |
|---|---:|---:|---:|---:|
| None | 6.670 | 10.861 | 43.548 | — |
| [Grouped Q/K/V/gate](../../benchmarks/experiments/2026-12-30-glimmer-attn-cache-inputs-EDJyQEl4bLDr.md) | 6.517 | 10.874 | 43.478 | 0.154% |
| [Output](../../benchmarks/experiments/2026-12-30-glimmer-attn-cache-outputs-vEMdmPl05GbM.md) | 6.531 | 11.024 | 43.482 | 0.147% |
| [Both](../../benchmarks/experiments/2026-12-30-glimmer-attn-cache-both-u0yjhjIBe4Zn.md) | 6.432 | 11.054 | 43.417 | 0.322% |

The first two timing columns are warm HIP kernel times on `code`, not PM4 wall measurements. Even with ordinary gate/up reads, gate/up took 0.193 ms longer per round when both attention projections streamed. Only the combination cleared 0.30% in the four-way rotation. All arms reproduced the same 42 outputs and 1,179 rounds.

The installed kernels won all six passes of the [paired generation test](#reproduce-the-uncached-hipengine-workload). Wall time fell from 43.374 to 43.205 s and from 43.491 to 43.318 s in reverse order. The median paired gains were 0.396% and 0.387%. Across both runs, decode saved 0.147 ms per round. Streaming applies to compact four-plane groups with narrow segments and to wide attention outputs at 16 rows. Other row counts and weight layouts keep their original readers.

Standalone `fast` took 43.355 s. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), it took **41.928 s vs Citri's 41.887 s**. That 0.10% difference is smaller than the timing floor. Decode still took 30.690 vs 30.160 ms per round (142.68 vs 145.19 tokens/s). Both engines took 1,140 rounds but generated different text. hipEngine spent 0.604 s more in decode and 0.563 s less outside it.

### Finish rotary in the projection kernel

**Keep the separate rotary kernel.** With [attention streaming](#stream-only-the-attention-weights) installed at `32baaf448d`, the [fused trial](../../benchmarks/experiments/2026-12-30-glimmer-project-rotary-ExTKHcDWubfm.md) reduced the target tree graph from 530 to 478 nodes. The last block to finish each query or key head normalized and rotated all 16 rows. Value blocks wrote directly to the cache. Siblings with the same rotary position still occupied distinct slots. All 72 operator cases matched the separate kernels, including invalid positions and partial cache tails.

The warm HIP `code` trace measured 3.105 → 2.801 ms per round from the start of the tree projections to attention, including the five independent tap copies regardless of their order. Of that saving, 0.217 ms was time between kernels. The [unprofiled PM4 comparison](#reproduce-the-uncached-hipengine-workload) went the other way. Wall time rose from 43.080 to 43.247 s, and decode took 0.148 ms more per round. All three passes lost. Summed over the passes, decode was slower on every prompt despite identical output IDs and verification schedules.

The final standalone W7900 run took 43.366 s on `fast` and 90.781 s on `production`. On the [39 matched requests](#compact-fast-verifier-and-uncached-comparison), `fast` took **41.940 s vs 41.887 s** for the same unpatched Citri control. Both took 1,140 rounds and generated different text. Decode ran at 142.67 vs 145.19 tokens/s (30.694 vs 30.160 ms/round). hipEngine spent 0.608 s more in decode and 0.555 s less outside it. The wall difference is below the 0.30% timing floor, not evidence of a win for either engine.

### Production promotion gate

On 2026-12-30 the integer verifier was promoted to `production` for gfx1100 greedy DFlash after the full model-quality gate passed on the W7900 (`epyc`, target `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, draft `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`). `production` and `fast` now select `uniform_int8_bf16` for `dflash_uniform_verify` and `dflash_uniform_t16_verify`, use `pm4_tree16`, and bind `uniform_verify_variant`; `strict` keeps the exact variants and `hipgraph`. The two manifests differ only in their profile label.

- **Gold likelihood, retrieval and determinism:** `respublic.py goldprod production` ran `scripts.quality_gate.evaluate` over 10,335 gold tokens with the draft attached and production weights loaded as 417 compact `tiles` matrices (13,778,179,328 bytes). Mean ΔNLL against exact verification was **+0.001320 nats/token** (limit 0.005); the largest category was mixed JA/EN **+0.005097** (limit 0.02). Both arms recovered **16/16** retrieval numbers. Three candidate repeats had no deterministic mismatches and all logits were finite. Load peak was 18,713,058,876 tracked bytes and the session returned to zero after close.
- **Task battery:** `scripts/model_evals.py run --reasoning low` on the public server, one request at a time, context 32,768, prefix cache off, then `compare` fast against strict. Fast passed **230/244** (tools 73/76, code 37/40, math 70/72, instructions 50/56) in 480 s; strict passed **227/244** (tools 74/76, code 38/40, math 68/72, instructions 51/56) in 919 s. Net losses were 1 in tools, 1 in code, −2 in math (a gain) and 1 in instructions, all within the limit of 1 per task. Four items were lost and three gained (`exact p = 1.000`). Fast averaged 149.5 output tokens/s against 73.2 for strict.
- **Ownership and lifecycle:** the gfx1100 live suite covers production and fast resident tiles, generated-KV isolation, staged prompt taps, seeded target draws, prefix reuse, tree commit and resume, long draft-cache compaction, prefill cancellation and selector edges; see the promotion worklog entry for the exact pass count.

### Reproduce the uncached hipEngine workload

1. Load the [local target and draft](#local-baseline) together with `backend="hip_gfx1100"`, `execution_profile="fast"` (now the same integer route as `production`), `speculative_provider="dflash"`, `max_sequence_length=4096`, `max_active_requests=1` and `prefix_cache="off"`. Do not force a submission transport.
2. Use `_read_prompt_rows(DEFAULT_SOURCE_PROMPTS)` and `_category_material` from `scripts/qwen4exp_canonical_ar_bench.py` in `CANONICAL_CATEGORIES` order. Tokenize each category once with the Glimmer tokenizer and `add_special_tokens=True`. Repeat the **IDs**, including the leading special token, and truncate to 512. Do not add a chat template.
3. Append rows from `benchmarks/prompts/laguna-target-ar-code-general-ja-heldout.jsonl` and `benchmarks/prompts/mtpbench-code-repetition.jsonl` in file order where `id` starts with `heldout_` or `split` is `heldout`. Tokenize only `messages[0].content`, with the same special-token setting. The 14 inputs total 2,495 tokens. `token_ids_sha256` from the same script on the concatenated IDs gives `f1101efbdf189e78dde5e97c91cd8babf1d1d117739a6d0d83c762ca30d43852`.
4. Call `LLM.generate_speculative_detailed` on one ID sequence at a time with `SamplingParams(max_tokens=129, temperature=0, ignore_eos=True)`. Warm the full set once, then time three passes. In paired runs alternate which arm goes first on each input and reverse that order each pass. Sum wall seconds around the API calls. Divide total output transitions by the sum of the provider's `last_decode_seconds` for decode rate. Count target rounds from the change in `counters.target_forwards` minus the prefill. Require repeatable IDs per arm and inspect `telemetry.diagnostics['verify_graph']` for launch counts and fallback. Drop the Rust copy case **only** for cross-engine comparisons.

### Earlier eight-row results

`rocprofv3 --kernel-trace` on a fixed eight-row tree, canonical code warmup plus replay, recorded 4,765.55 ms of summed dispatch time. The two-wave Q4 row kernel accounted for 2,905.80 ms and Q4 prefill for 1,083.18 ms. These include capture and warmup; they are not per-request wall times. Selector projection took 43.74 ms, the transition lattice 1.15 ms and path compaction 0.47 ms. Prompt attention took 12.57 ms. The next large opportunity is weight traffic, not eliminating path compaction.

- **C1–C6, C11–C12, D5, D10:** the exact draft consumes BF16 activations. There is no unused INT8 preparation to remove there. The separate integer prototype reuses codes, scales and sums within a projection group. Target residual normalization and the verification attention gate are already fused. Draft K/V grouping, further producer fusion and barrier changes were not benchmarked separately.
- **C7–C10, E8:** [one wave per selector component](../../benchmarks/experiments/2026-12-29-glimmer-selector-ARkbGHv3SJn3.md) reduced held-out tree wall time from 64.680 to 64.044 seconds with the same 1,254 rounds and all 30 greedy sequences intact. Keep it. Graph caches distinguish width and branch layout. Linear proposals reuse chain verification, and prompt lookup bypasses the neural draft on a full match. Host path selection and draft synchronization remain; do not count them as removed.
- **D6–D9, D11, E5, F1, F9:** the resident Glimmer cache is contiguous BF16, not paged Q8. There is no next page to prefetch or Q8 tile to unpack. A hybrid cache needs matching write, read, snapshot and restore implementations before a retrieval comparison. The short/long attention tests exercised graph recapture and exact rows at the split change.
- **F2–F8:** `9719285fbd` checks cancellation between prefill chunks and decode rounds. The W7900 live suite passed all 29 tests across `test_live_muse_glimmer_dflash2.py`, `test_live_muse_glimmer_prefix_cache.py` and `test_gpu_muse_glimmer_attn_short_mode.py`. These cover interrupted prefill, reuse after edits and alternating conversations, and target/draft restoration. Prefixes resume at aligned chunks, not arbitrary system boundaries. No new asynchronous disk prefetch, cross-tenant sharing or buffer clearing policy shipped.
- **F10:** the prototype allocated 14,120,420,352 extra bytes for integer weights and scratch. The [single-layout verifier](#single-layout-verifier) removes the second copy. The XTX still needs an on-device run.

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
