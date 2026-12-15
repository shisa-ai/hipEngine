---
status: current
owns: The Qwen4-35B-A3B gfx1151 speed campaign: target set, current gap, ranked work plan, measurement protocol, and completion criteria.
---
# Qwen4-35B-A3B: close the same-host gap

Status: 2026-12-11, revamped. The verified diagnosis of the previous loop is
[`ANALYSIS-OPTIMIZATION-GAP.md`](../ANALYSIS-OPTIMIZATION-GAP.md); this is the
execution board. The optimization loop is [`OPTIMIZATION.md`](../OPTIMIZATION.md);
the production quality gate is [`EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md) §4.

## 1. Objective

Make Qwen4-35B-A3B on the Radeon 8060S (`gfx1151`) the fastest
production-quality engine on the same host, measured on the same prompts and
with the same greedy protocol as the public comparison at
[strix.jreb.nl](https://strix.jreb.nl/). "Production-quality" means the
`production` profile passes the model-quality gate on the unsloth UD-Q4_K_XL
artifact. Strict-relative KL and top-1 are diagnostics, not the bar.

Targets at the 3,669-token prose prompt unless stated:

| Metric | Current `production` | Same-file best (Gufo/Loom) | Best 3,669-token external | Campaign target |
| --- | ---: | ---: | ---: | ---: |
| Prefill tok/s | 1,746–1,852 | 2,835 (Gufo) | 3,509 (Crucible) | ≥ 3,000 |
| Decode tok/s, MTP | 52.0 code (1.15× AR); 30.4–39.5 general (0.68–0.88×) | 79.0 (Loom) | 91.0 (Halogen) | ≥ 90 |
| Decode tok/s, AR | 44.3–46.9 | — | 69.9 (Halogen) | ≥ 60 |
| Aggregate decode at C8 | 49.0–49.7 (C2 35.7–36.8, C4 40.0–41.0) | — | 234.8 (Ciru MTP-3) | ≥ 200 |
| Production profile | passing (2026-12-11) | — | — | default, gate pass |

The 175,533-token code prompt is the long-context check. The top engines hold
110.8–168.4 decode and 2,996–4,367 prefill (first 4,500 tokens); llama.cpp
falls to 21.6–38.0 decode and 321–341 prefill. We have not measured our
long-context rows yet; that is a campaign item, not a claim.

## 2. Fixed platform and artifact

| Field | Value |
| --- | --- |
| Host | AMD Ryzen AI Max+ 395 / Radeon 8060S, `gfx1151`, 125 GiB visible, kernel 7.3.1-1-cachyos |
| Model | unsloth/Qwen4-35B-A3B-GGUF, UD-Q4_K_XL (revision `baa46a43`), 35.4 GiB in two shards |
| Draft | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GiB) beside the target; admitted by the 35B MTP layout; end-to-end generation works (9/21 candidates in a 16-token smoke), speed pending |
| Vision | `mmproj-BF16.gguf`; out of scope for this campaign |
| Profiles | `strict` reference, `production` passing, `fast` alias for the same selections |
| Backend | `hip_gfx1151` |

The `fast` lane is the Flash-Next UD production composition overlaid on the
35B strict plan: routed F16 experts, WMMA QSA prefill, the F16 router, the
dense-wide Q8 route, the F16 dense GEMM, and row-split GDN. Every route keeps
its 35B strict fallback. The Qwen4-35B-A3B plan key comes from geometry
(`token_embd.weight` hidden size) and expert storage, not a tensor-inventory
digest.

## 3. Comparison set (updated 2026-12-11)

The site is the broadest same-host, same-model comparison we have. Its rows
are author-reported; reproduce a row before publishing a ratio from it. The
full table is on the site; the leaders on its default 175,533-token code
prompt are:

| Engine | Weights | Mode | Decode tok/s | Prefill tok/s | KLD raw vs FP8 |
| --- | --- | --- | ---: | ---: | ---: |
| Ciru MASTERCLASS v6.0 | Ciru G4/G3 + Q8 PLE | DFlash2 | 168.4 | 4,367 | n/a |
| Ciru MASTERCLASS v6.0 | same | MTP-3 | 151.8 | 4,305 | n/a |
| Loom 0.3.0 | UD-Q4_K_XL | DFlash2 | 118.1 | 3,855 | n/a |
| Loom 0.3.0 | UD-Q4_K_XL | “auto” | 117.7 | 3,871 | n/a |
| Gufo 0.41.0 | UD-Q4_K_XL | DFlash2 | 117.0 | 3,222 | 0.159 |
| Loom 0.3.0 | UD-Q4_K_XL | MTP | 116.9 | 4,042 | n/a |
| Crucible 0.44.0 | EXL3 | MTP | 113.2 | 3,404 | 0.158 |
| Halogen 0.22.4 | HT4 | MTP | 112.9 | 3,166 | 0.196 |
| Gufo 0.41.0 | UD-Q4_K_XL | MTP | 110.8 | 2,996 | 0.159 |
| Gufo 0.41.0 | Q8_0 | MTP | 109.4 | 2,959 | 0.122 |
| Crucible 0.44.0 | EXL3 | DFlash2 | 98.7 | 3,401 | 0.158 |
| FastAsFuck 1.8.0 | P02_SweetSpot | MTP | 88.0 | 2,894 | n/a |
| Ciru MASTERCLASS v6.0 | same | AR | 72.6 | 4,480 | n/a |
| libosmos 0.28.1 | FP8 | MTP | 70.5 | 1,819 | n/a |
| Halogen 0.22.4 | HT4 | AR | 65.9 | 3,131 | 0.196 |
| Crucible 0.44.0 | EXL3 | AR | 59.0 | 3,405 | 0.158 |
| FastAsFuck 1.8.0 | P02_SweetSpot | AR | 53.9 | 2,972 | n/a |
| libosmos 0.28.1 | FP8 | AR | 27.8 | 1,847 | n/a |
| llama.cpp 1.1.1 | UD-Q4_K_XL | MTP | 38.0 | 321 | n/a |
| llama.cpp 1.1.1 | UD-Q4_K_XL | AR | 21.6 | 341 | n/a |

The site's December 10 rerun at the 3,669-token prose prompt is the short-prompt
view: Halogen HT4 MTP 91.0 / 3,045, Crucible EXL3 MTP 90.5 / 3,509, Ciru MTP-3
82.8, Loom UD-Q4_K_XL MTP 79.0, Gufo UD-Q4_K_XL MTP 72.4 / 2,835,
FastAsFuck MTP 68.4 / 2,962, libosmos FP8 MTP 39.7 / 2,012, and llama.cpp Q4
MTP 45.5 / 876. Ciru and Loom prefill cells on the short prompt are cold
first-request rates and are not comparable.

What the table means:

- **Same-file target:** Gufo 0.41.0 and Loom 0.3.0 on UD-Q4_K_XL. They are the
  rows our artifact can be compared with directly.
- **Overall target:** Ciru, Crucible, Halogen and FastAsFuck use their own
  packs. Their rates are engine-plus-format rows; they set the class to beat,
  not a same-file ratio.
- **llama.cpp is no longer the bar.** The 2026-12-05 README row (1,251–1,283
  prefill, 41.52–41.60 decode) remains our matched public comparison, but the
  top engines are 2–4× beyond it.
- **The top decode rows are drafted.** Ciru, Loom, Gufo, Crucible and Halogen
  all run MTP or DFlash2. Our 45 tok/s is AR. The MTP head is on disk; the
  missing piece is the 35B contract.
- **What is adoptable.** The per-engine mechanisms, the gap decomposition and
  the ranked adopt list are in
  [QWEN4-35B-EXTERNAL-MECHANISMS.md](../QWEN4-35B-EXTERNAL-MECHANISMS.md). The
  short version: Gufo's kernel mechanisms (MIT), the long-context serving
  batch, and the MTP draft cost/acceptance come first; the external weight
  formats do not.

## 4. Current state

Measured 2026-12-11 on the host above, canonical AR fixture, compact capture,
three measured runs per case and one warmup. The production columns are from
the same-session A/B; the strict columns are from the earlier same-day run:

| Case | Strict prefill | Production prefill | Strict decode | Production decode |
| --- | ---: | ---: | ---: | ---: |
| code, 512 | 506 | 1,746 | 45.2 | 46.9 |
| general_en, 1,024 | 505 | 1,852 | 42.6 | 44.3 |
| code, 4,096 | 480 | 1,772 | 44.1 | 46.3 |
| mixed_ja_en, 4,096 | 488 | 1,775 | 44.1 | 46.3 |

llama.cpp HIP on 2026-12-04, same host: 1,166–1,285 prefill, 41.6–43.8 decode.
The public 4K/128 rows are 549.1–550.5 prefill and 43.91–43.94 decode for
hipEngine, 1,251.4–1,283.3 and 41.52–41.60 for llama.cpp. Those are the strict
path; `fast` is the current speed lane.

The 2026-12-11 model-gate run on the production plan: mean ΔNLL +0.0009
nats/token, retrieval 16/16, two repeats bit-identical. The largest category
is mixed_ja_en +0.0185 against the 0.02 limit; code is −0.0054 and general_ja
+0.0065. The plan keeps the dense F16 prefill and the GDN rowsplit decode and
restores the strict GDN prefill: the tiled rowsplit prefill alone measured
mixed_ja_en +0.0185, while rolling back both the dense F16 and the GDN
rowsplit measured +0.0262. Artifact:
`benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-gdn-prefill.json`.
`production` is no longer withheld; `fast` resolves to the same selections.

Stage ranking, 4,096-token prefill, strict path at `ebc81c8af` (the last full
stage trace), from the verified analysis. The comparison is strict hipEngine
against llama.cpp HIP, not Gufo. The `fast` lane has since replaced some of
these routes, so the table ranks the strict path's time; the first Lane B task
is a fresh trace of the current `fast` profile, and the ms targets below are
projections from this table until that trace exists.

| Stage | hipEngine ms | llama.cpp ms | Gap ms | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Dense Q8 + gated-residual up | 3,405.9 | 756.4 | +2,649.5 | 4.50× |
| Routed experts | 1,991.6 | 976.4 | +1,015.2 | 2.04× |
| GDN recurrence | 638.1 | 100.6 | +537.5 | 6.34× |
| Attention (dense + sparse) | 618.0 | 122.6 | +495.4 | 5.04× |
| BF16 projections + other | 823.4 | 1,244.3 | −420.9 | 0.66× |
| **Total** | **7,477.0** | **3,200.3** | **+4,276.8** | **2.34×** |

Decode at 4K, same strict-path trace: 1,150 dispatches/token, 81 graph
launches/token, 16.7% GPU idle. The `fast` lane decodes only 2–4% faster, so
the launch structure is similar. The largest single kernel is
`gguf_q8_0_pack8_fixed_dpp_decode_kernel` at 952.8 ms over 31,750 calls (250
per token). This is a launch-and-fusion problem, not a bandwidth one.

## 5. Plan

### Lane 0 — ship the current win

Landed 2026-12-11. The mixed_ja_en regression was bisected to the tiled GDN
rowsplit prefill (two prompts, 266 tokens); the production plan restores the
strict GDN prefill and keeps the dense F16 prefill and the GDN rowsplit decode.
The gate passes with mean ΔNLL +0.0009 and mixed_ja_en +0.0185; the artifact is
`benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-gdn-prefill.json`.
`_WITHHELD_PRODUCTION` is empty, so the production plan is the default and the
`fast` profile resolves to the same selections.

Check: gate exit 0; `production` manifest selected through `LLM.generate()`
and `hipengine serve`.

### Lane A — decode and serving

1. **MTP for the 35B geometry.** The sidecar contract is ported: 41 blocks
   including the NextN block at 40, hidden 2,048, 16 heads / 2 KV heads, 256
   experts / 8 routed, 512 FFN, residual rank 256. The final mixer is
   `blk.40.nextn.hc_head_{norm,down,up}`, and the merged
   `hc_{attn,ffn}_down_inject` rows (260×8192 = 256 low-rank rows plus 4 inject
   rows) are split at 256 into the slots the runtime binds. The loader
   auto-detects the layout; the layer-level GPU draft forward passes and the
   provider is registered for the 35B plan key. A 16-token `LLM.generate` smoke
   accepted 9 of 21 draft candidates across 6 cycles. The 10-prompt economics
   is a diagnostic: overall 0.90× AR, code 1.15×, general_en 0.88×, general_ja
   0.68×, mixed_ja_en 0.84×; acceptance 53.6%. Only 3 of 10 greedy outputs match
   AR, because the verifier runs prefill-shaped kernels. The Q8 draft is the
   cost and the mismatch; MTP stays opt-in. Next: a Q4 sidecar matching the
   target's expert quant, then re-measure and gate. Check: greedy parity with AR
   on the canonical 12 cases; decode ≥ 1.5× AR.
2. **One graph per token and fusion.** Collapse the 81 graph launches and 185
   direct launches per token; fuse Q8 pack8, gated-residual up/down and norm
   where the shapes are fixed. Check: dispatches/token and idle time down,
   decode +10%.
3. **Concurrency.** The 2026-12-12 wave measures C2 35.7–36.8, C4 40.0–41.0
   and C8 49.0–49.7, against a 44.3–46.9 single-stream. The aggregate scales
   only 1.09× from one stream to eight. The opt-in AR batch is width 4 at
   `max_sequence_length <= 2048` and MTP rows do not join it; the 3k-token wave
   prompts exceed the envelope. Next: extend the long-context batch and batch
   MTP rows. Target ≥ 200 tok/s at C8 and ≥ 180 at C16. The external 8–16-slot
   rows are the class.

### Lane B — prefill kernels, in gap order

0. **Trace the current `fast` profile** at 4,096 tokens and re-rank the
   stages. The table above is the strict path; the fast lane replaced some
   routes, so this trace decides which family is actually largest now.
1. **Dense Q8 + gated-residual up** (3.4 s strict-path family, 4.5× llama.cpp):
   a Q8_1-activation WMMA/MMQ GEMM at the 40 TFLOP/s class. This is the
   largest single family on the last full trace and the engine-wide lever.
2. **Expert down** (1.0 s strict-path family, 2.0×): routed WMMA in place of
   `gguf_k_selected_grouped_k512_reuse`; drop the exact-repair passes once
   gate/up runs under production.
3. **GDN** (0.64 s strict-path family, 6.3×) and **attention** (0.62 s, 5.0×):
   chunked/row-split recurrence and a WMMA prefill attention kernel that beats
   the current tiled route at 16 query heads.
4. **Re-screen the `re-screen` rows** in
   [`benchmarks/EXPERIMENTS.md`](../../benchmarks/EXPERIMENTS.md) under the
   operator gate before writing new kernels. Several were rejected only by the
   retired strict-KL gate.

| Move | Mechanism | Expected effect | Gate | First check |
| --- | --- | --- | --- | --- |
| 0 | Quality-gate bisect of the UD lane | Ships the 3× prefill lane as production | Model gate | `production` selected |
| A1 | MTP sidecar for the 35B geometry | Decode 45 → 90+ | Operator + model | Greedy parity |
| A2 | One graph per token, fusion | Decode +10% | Operator | Dispatches/token |
| A3 | C2–C16 serving | C8 ≥ 200 tok/s | Model | Wave aggregate |
| B0 | Trace the current `fast` prefill | Re-ranks Lane B | None | 4K kernel trace |
| B1 | Dense Q8/GR WMMA/MMQ | Recover most of the 3.4 s strict-path family | Operator | 4K prefill |
| B2 | Expert-down WMMA | Recover most of the 1.0 s strict-path family | Operator | 4K prefill |
| B3 | GDN + attention | Recover most of the 1.26 s strict-path family | Operator | 4K prefill |

## 6. Measurement protocol

**Internal A/B.** Canonical fixture
`benchmarks/fixtures/qwen4exp_canonical_ar_p512_p1024_p4096.json` (12 cases,
exact token ids), the existing AR harness, one warmup and three measured runs,
median, arms alternating in one session. Operator gate per kernel:
[`EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md) §4.1, float64 reference,
rows 1/7/33/4,096, tile boundary ±1 and ragged tails. Model gate at promotion:
`scripts/quality_gate.py`; the 2026-12-11 gate passes with mixed_ja_en
+0.0185 as the largest category.

**Cross-engine.** Six matched prompts at 3,669 / 5,079 / 31,269 / 43,441 /
126,126 / 175,533 tokens, 128 greedy output tokens, raw completions with no
chat template; prefill and decode reported separately. Concurrency: C2/C4/C8/C16
waves of the four fixtures, 512-token cap, aggregate decode = total generated
tokens after the first token over the wave; report first-text and per-stream
latency. Record engine version, quant, KV policy, context, slots, host power
profile and the exact command. A row without identity is discarded.

**Rules.** Do not telescope cross-engine ratios into causal decompositions.
The site's rows are external; our own A/B decides. Do not tune to prompt text,
token ids or fixture identity. An MTP speedup needs a true no-MTP AR baseline
from the same script, prompts and timing window.

## 7. Completion criteria

- `production` is the default for the 35B UD-Q4_K_XL artifact and passes the
  model gate.
- 3,669-token prefill ≥ 3,000 tok/s, decode ≥ 90 MTP / ≥ 60 AR, C8 ≥ 200 tok/s.
- The 175,533-token code prompt is measured and reported next to the same-file
  Gufo/Loom rows.
- Gold NLL within 0.005 overall and 0.02 per category; retrieval 16/16; task
  battery no worse than strict.
- Every kept move has one `benchmarks/EXPERIMENTS.md` row and a commit; every
  rejected move has one row and no code.

## 8. Risks and open questions

- The 35B MTP sidecar is a different layout, not only different dimensions:
  its final mixer lives under `blk.40.nextn.hc_head_*`, and its hyper-connection
  down/inject rows are merged into one tensor. The loader and runtime need a
  layout variant and views; the first check is a one-request chain, not a full
  gate.
- DFlash2 for Qwen4 needs the RadixArk draft weights, which are not on this
  host. MTP is the first drafter; DFlash2 is a later option.
- The site's top rows use different weight formats. A same-file comparison is
  Gufo/Loom UD-Q4_K_XL only.
- Long-context prefill is unmeasured on our side. The site's 175k rows and
  llama.cpp's 321–341 prefill rows show the regime; we need our own row.
- Thermal drift on this host: run blocks in the settled state, one engine
  resident at a time, and record the power profile.

## 9. References

- [Verified gap analysis](../ANALYSIS-OPTIMIZATION-GAP.md)
- [Optimization loop](../OPTIMIZATION.md)
- [Production quality gate](../EXECUTION-PROFILES.md)
- [External engines](../reference/EXTERNAL-ENGINES.md)
- [Model card](../model-cards/MODEL-QWEN4-35B-A3B.md)
- [Experiment log](../../benchmarks/EXPERIMENTS.md)
- [strix.jreb.nl](https://strix.jreb.nl/)
