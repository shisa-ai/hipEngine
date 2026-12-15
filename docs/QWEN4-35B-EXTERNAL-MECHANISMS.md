---
status: current
owns: The 2026-12-12 Qwen4-35B external-engine mechanism comparison, the gap decomposition, and the ranked adopt list under hipEngine's accuracy gate.
---
# Qwen4-35B external engines: what makes them fast, what we can adopt

The 2026-12-10 same-host rows put the same-file Gufo and Loom engines at
2,996-4,042 prefill tok/s and 110.8-118.1 drafted decode tok/s. hipEngine's
production plan measures 1,746-1,852 prefill and 40.5 drafted / 44.3-46.9 AR
decode. The external engines are faster for four reasons, in this order:

1. **Speculative decoding with a high-acceptance draft and a shortlist head.**
   Every fast row drafts: Ciru MTP-3/DFlash2, Loom MTP/DFlash2, Gufo
   MTP/DFlash2, Crucible MTP/DFlash2, Halogen drafter-v2, FastAsFuck MTP and
   libosmos inline MTP. The external MTP/AR ratio is 1.6-2.5x; ours is 0.90x.
   The shortlists are 64k-98k draft rows (Crucible 64k, FastAsFuck 93k English/
   code, our `MTPSubsetHead` 98k) while the verifier keeps the full vocabulary.
2. **F16/BF16-operand kernels in every family.** Gufo, Loom and Crucible run
   the reduced-precision class for attention, routed experts, hyper-connections,
   dense projections and GDN. Our production plan already runs that class for
   most families; the F16 dense projection is the one route our model-quality
   gate rejects. The remaining ~1.7x prefill gap is kernel efficiency, not the
   operand class.
3. **A compiled or fused decode graph and a multi-slot serving layer.** The
   external AR decode is 59-72.6 tok/s against our 44.3-46.9, and the external
   C8 aggregate is 130-234 tok/s. Our first 35B wave measures C2 35.7-36.8,
   C4 40.0-41.0 and C8 49.0-49.7 tok/s, so the aggregate scales only 1.09x from
   one stream to eight. The opt-in AR batch is limited to 2048 positions and
   MTP rows do not join it.
4. **Their own weight formats** (EXL3, FP8, HT4, GPTQ-Int4). The same-file
   Gufo/Loom already beat us on UD-Q4_K_XL, so the format is not the reason for
   the gap; it sets the cross-format class.

The accuracy constraint decides what is adoptable. The external engines report
KLD 0.158-0.196 against FP8; our production gate is gold-text NLL with a 0.02
per-category limit, and the F16 dense route fails it at +0.028. We can adopt
their kernel efficiency, draft discipline and serving structure; we cannot
adopt their arithmetic wholesale or treat their KLD as our gate.

## The rows

Author-reported rows from <https://strix.jreb.nl/>, 2026-12-10 rerun. The
same-file rows use UD-Q4_K_XL; the others use their own packs, so they set the
class rather than a same-file ratio. Decode and prefill are the site's 175,533
code-prompt columns; C8 is the site's aggregate decode.

| Engine | Weights | Draft | Decode | Prefill | C8 | KLD |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Ciru MASTERCLASS v6.0 | Ciru G4/G3 + Q8 PLE | DFlash2 | 168.4 | 4,367 | — | n/a |
| Ciru MASTERCLASS v6.0 | same | MTP-3 | 151.8 | 4,305 | 234.8 | n/a |
| Loom 0.3.0 | UD-Q4_K_XL | DFlash2 | 118.1 | 3,855 | 189.0 | n/a |
| Loom 0.3.0 | UD-Q4_K_XL | MTP | 116.9 | 4,042 | — | n/a |
| Gufo 0.41.0 | UD-Q4_K_XL | DFlash2 | 117.0 | 3,222 | 154.0 | 0.159 |
| Gufo 0.41.0 | UD-Q4_K_XL | MTP | 110.8 | 2,996 | 153.1 | 0.159 |
| Crucible 0.44.0 | EXL3 | MTP | 113.2 | 3,404 | 160.0 | 0.158 |
| Halogen 0.22.4 | HT4 | MTP | 112.9 | 3,166 | 176.1 | 0.196 |
| Crucible 0.44.0 | EXL3 | DFlash2 | 98.7 | 3,401 | — | 0.158 |
| FastAsFuck 1.8.0 | P02_SweetSpot | MTP | 88.0 | 2,894 | 129.7 | n/a |
| Ciru MASTERCLASS v6.0 | same | AR | 72.6 | 4,480 | — | n/a |
| libosmos 0.28.1 | FP8 | MTP | 70.5 | 1,819 | 128.4 | n/a |
| Halogen 0.22.4 | HT4 | AR | 65.9 | 3,131 | 153.7 | 0.196 |
| Crucible 0.44.0 | EXL3 | AR | 59.0 | 3,405 | 161.0 | 0.158 |
| FastAsFuck 1.8.0 | P02_SweetSpot | AR | 53.9 | 2,972 | 112.6 | n/a |
| libosmos 0.28.1 | FP8 | AR | 27.8 | 1,847 | 105.9 | n/a |
| llama.cpp 1.1.1 | UD-Q4_K_XL | MTP | 38.0 | 321 | 89.8 | n/a |
| llama.cpp 1.1.1 | UD-Q4_K_XL | AR | 21.6 | 341 | 83.7 | n/a |
| **hipEngine production** | **UD-Q4_K_XL** | **MTP** | **40.5** | **1,746-1,852** | **49.0-49.7 (C8; C2 35.7-36.8, C4 40.0-41.0)** | **n/a** |
| **hipEngine production** | **UD-Q4_K_XL** | **AR** | **44.3-46.9** | **1,746-1,852** | **—** | **n/a** |

The site's C8 rows for the engines not in the single-stream table: vLLM +
libstrix GPTQ-Int4 MTP 132.1 / AR 118.3 (C16 146.1 / 150.8); Loom AR 175.4;
Gufo Q8_0 MTP 127.5.

## What each engine does

| Engine | Source | Mechanism | Adoptable under our gate |
| --- | --- | --- | --- |
| Ciru | Private | Own G4/G3 weights plus Q8 PLE; MTP-3 and DFlash2; the strongest prefill (4,367-4,480) and C8 (234.8) | The class only; no source |
| Loom | [ROCm/hrx-system](https://github.com/ROCm/hrx-system), Apache-2.0 | A compiler/runtime for model programs; `vision-mtp` preset, draft depth 3, 4,096 prefill capacity, elastic 4-16 row pool, 1M context, 64 pending requests | The compiled/fused prefill and multi-stream serving ideas; the compiler is an architecture port |
| Gufo | [gufo-org/gufo](https://github.com/gufo-org/gufo), MIT; local `~/gufo-src` at `9cad139` | Per-model F16/BF16 HIP kernels (QSA, routed wave64 MoE, HC, dense, GDN), MTP and DFlash2, 16 sessions x 5,120 | **Yes** - port-approved for the Qwen lanes; the old gap matrix lists the specific kernels |
| Crucible | [jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo), Apache-2.0 | Zero-Python EXL3/FP8 server; exact MTP/DFlash2; 16 slots; 64k-token shortlist with `--draft-q 0.3`; 4,048 prefill at 43K and 376.1 tok/s at 12 streams | The shortlist, the 16-slot serving and the prefill structure; not the EXL3/FP8 format |
| Halogen | [peonist-ai/halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server), proprietary | HT4 checkpoint, drafter-v2, 8 slots over one 1M pool, greedy pinned by `HALOGEN_TEMPERATURE=0` | The serving/draft class; the engine is container-only |
| FastAsFuck | [Cheblan/fastasfuck](https://github.com/Cheblan/fastasfuck), AGPL-3.0 | llama.cpp fork; P02 HT4+Q5/Q6 plus the 1207 MTP; two-stage draft head, suffix drafting, 93k English/code shortlist, 8 slots, 1M; 108.7 tok/s P1 and 182.8 tok/s suffix | The two-stage head and suffix-drafting ideas; AGPL and fork constraints |
| libosmos | [mrsirg97-rgb/libosmos](https://github.com/mrsirg97-rgb/libosmos), MIT | FP8/Q4/GSQ packs; unified 512-token paged KV; inline MTP; 8/16 parallel; 1M context; bit-exact determinism across streams | The paged KV (we have `KVLiveSpans`) and the 16-parallel serving; not the format |
| llama.cpp | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT | Mainline GGUF; `draft-mtp`; 4,096 batch; no fused MoE or QSA specialization | The baseline, not the bar |
| vLLM + libstrix | Apache-2.0 | vLLM continuous batching over libstrix FP8/GPTQ-Int4 kernels; 16 lanes | The continuous-batching serving; not the format |

The site's rerun scripts are the configuration evidence: the Gufo script uses
`--speculative mtp` or `dflash2` with the RadixArk draft; the Loom script
stages `draft_depth 3`, `prefill_capacity 4096` and 4/16 rows; the FastAsFuck
script runs the comparison with the two-stage heads and suffix drafting
disabled, which is why its site row (88.0) is below its own README (108.7).

## Where our time goes

- **Prefill, 1.7-2.2x behind the same-file engines.** Our 1,746-1,852 against
  2,996-4,042. The strict-path trace ranks dense Q8 + gated residual (3.4 s),
  routed experts (2.0 s), GDN (0.64 s) and attention (0.62 s). The
  [cross-engine gap matrix](QWEN4EXP-CROSS-ENGINE-GAP-MATRIX.md) measured the
  family ratios against Gufo at QSA 10.2x, routed experts 5.7x, HC 4.9x, dense
  3.6x and GDN 2.9x, and attributed the gap mainly to the operand class. The
  production plan now runs the F16 class for the gated families; the remaining
  gap is the kernel's tile/dispatch efficiency, not a missing arithmetic route.
- **Base AR decode, 1.3-1.6x behind.** Our 44.3-46.9 against 59-72.6. The
  strict trace shows 250 decode-kernel launches per token; the external engines
  fuse the decode chain and keep a persistent graph. The campaign's Lane A2
  (one graph per token, fused Q8 pack8, gated residual and norm) is the lever.
- **Drafted decode, 0.90x against 1.6-2.5x.** Our Q8 sidecar accepts 53.6% of
  candidates and costs more than the AR step it replaces. The external engines
  use the same class of MTP head but a 64k-98k shortlist, draft depth 3, a
  two-stage head or suffix drafting, and an efficient verifier. The next
  experiments are a Q4 sidecar matching the target's expert quant, the
  per-position acceptance, and the verifier's prefill-shaped arithmetic.
- **Concurrency, 2.7-4.8x behind.** The external C8 is 130-234; our 35B wave is
  C2 35.7-36.8, C4 40.0-41.0 and C8 49.0-49.7, against a 44.3-46.9
  single-stream. The aggregate scales only 1.09x from C1 to C8. The opt-in AR
  batch is width 4 at `max_sequence_length <= 2048`; the 3k-token wave prompts
  exceed it, and MTP rows never join the batch. The external engines allocate
  8-16 slots at 5k-1M and batch the decode. The campaign's Lane A3/PS10
  long-context batch is the first serving fix; the wave harness is the
  measurement.

## Ranked adopt list

1. **Port the Gufo prefill/decode kernel mechanisms** (MIT, port-approved;
   campaign Lane B1/A2). The specific candidates are the parallel expert-ID map,
   the grouped expert gather/GEMM/scatter with a fused SwiGLU gate/up, the
   reusable Q8_1 activation pack, the shape-specific HC-down and the
   runtime-selected routed tile width. Expected: most of the 1.7x prefill and
   part of the 1.5x AR decode. Gate: operator and model-quality, per kernel.
2. **Extend the serving batch beyond 2048 positions and batch MTP rows**
   (campaign Lane A3/PS10). The measured C8 49.0-49.7 against the external
   130-234 is the evidence that the current envelope is the blocker; the
   external 8-16 slots at 5k-1M are the target. Expected: C8 130-234. Gate:
   HTTP concurrency, isolation and the existing production-serving checks.
3. **Fix the MTP draft cost and acceptance** (campaign Lane A1). Start with a
   Q4 sidecar matching the target's expert quant, then measure the per-position
   acceptance and the verifier's prefill-shaped arithmetic. The 98k shortlist
   is already adopted from Gufo; the remaining levers are the draft layer's
   weight cost and the acceptance. Expected: 1.0-1.5x; the external class is
   1.6-2.5x.
4. **Evaluate DFlash2 as a second draft** (Gufo MIT; the RadixArk draft). The
   same-file DFlash2/MTP ratio is +5.6% for Gufo and +1% for Loom, and Crucible's
   DFlash2 is slower than its MTP on the site's prompts. Expected: a small
   gain over MTP for a large port; do it after the MTP and kernel work.
5. **Suffix drafting for code-edit and agentic workloads** (FastAsFuck idea;
   AGPL implementation, so reimplement from the concept). FastAsFuck reports
   182.8 tok/s on its agentic suite and +28% on a full-file refactor. The
   campaign's code task battery is the acceptance test; it does not replace
   the general MTP route.
6. **Paged KV and 1M-context serving** (libosmos; our `KVLiveSpans` already
   implements the ABI). The external engines keep 8-16 long-context slots
   resident; our long-context batch is the open piece. Fold this into item 2.
7. **Do not adopt the external weight formats now.** EXL3/FP8/HT4/GPTQ-Int4
   set the cross-format class, but the same-file Gufo/Loom already beat us on
   UD-Q4_K_XL. A new format needs its own quality baseline and does not fix the
   kernel or serving gaps.

## Evidence

- Rows, configs and rerun scripts: <https://strix.jreb.nl/>, 2026-12-10.
  The site's rows are author-reported; the same-file Gufo/Loom rows are the
  direct comparison.
- Gufo source: `~/gufo-src` at `9cad139`; `src/models/qwen38_flash_next/` for
  the target kernels and `src/models/qwen/hip/dflash/` plus
  `dflash_weights.cpp` for the DFlash2 draft. The MIT license and the Qwen-lane
  port approval are recorded in the repository's `AGENTS.md`.
- Loom `ROCm/hrx-system` `67dd137b`; Crucible `jaedync/crucible-strix-halo`
  `6a46d84`; FastAsFuck `Cheblan/fastasfuck` `5f271d9`; libosmos
  `mrsirg97-rgb/libosmos` `5664b53`. These are reference-only unless the lead
  approves a port; the license column above is part of that decision.
- Our measurements: the production gate
  `benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-dense-f16.json`;
  the production speed A/B in the [campaign](../campaigns/QWEN4-35B-A3B-CAMPAIGN.md);
  the MTP economics
  `benchmarks/results/2026-12-12-gfx1151-qwen4-35b-mtp-economics.json`; the
  concurrency wave
  `benchmarks/results/2026-12-12-gfx1151-qwen4-35b-concurrency-wave.json`.
- Family ratios and the earlier Gufo mechanism list:
  [QWEN4EXP-CROSS-ENGINE-GAP-MATRIX.md](QWEN4EXP-CROSS-ENGINE-GAP-MATRIX.md).
