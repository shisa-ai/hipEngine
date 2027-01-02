# Campaigns

Bounded model/hardware campaigns and optimization boards. Most are closed records
of what was tried, measured, and rejected. Documents marked `current` describe
active plans or campaign state.

Check each document's status before using it. A closed campaign is historical
evidence, not a current execution plan. Active campaigns guide their assigned
work but do not override project-wide instructions or normative contracts.
Before starting new work, search this directory for related experiments and
negative results.

For execution and resource ownership work, start with the [refactor roadmap](refactor/README.md). It groups the plans, estimates and post-mortems.

## Status board

Updated by hand. As of 2026-12-04, local `main` at `9a8e2bd44`. Before you pick
something up, read the linked worklog entry first. It is the authoritative
handoff and is more detailed than this board.

### Active on `main`

| Campaign | State | Pick up from |
| --- | --- | --- |
| Process efficiency / perflint ([`PROCESS-EFFICIENCY/PLAN.md`](PROCESS-EFFICIENCY/PLAN.md)) | First pass mostly delivered (`audit/audit.py perflint`, usage in `audit/PERFLINT.md`). Final acceptance is unfinished. Matched-agent effectiveness (M6) never ran and must not start without the lead's go-ahead. Full-profile certification is still unknown. | `worklog/entries/20261204T034541.036537Z-lhl-perflint-session-summary-51460c.md`. The remaining task is one bounded checklist that maps each requirement to its artifact, not another round of refinements. |
| Inference-optimization candidate execution ([`INFERENCE-OPTIMIZATION-EXECUTION.md`](INFERENCE-OPTIMIZATION-EXECUTION.md)) | Working checklist for all 155 triage candidates in order; loop `inference-optimization/candidates-20261220` (`open_or_partial_items`, baseline 155, 10 resolved: segment-aware chat tokenization kept in `85ffc7f7f`, batched strided vocab scans kept in `a17acb25a`, hipBLASLt per-shape override table kept in `fb03e8cc1`, FP16-WMMA QSA prefill indexer scoring kept in `7f294ccba`, INT8-WMMA GQA decode attention kept in `ce0f323c2`, longest-tiles-first causal prefill scheduling kept in `58a13e827`, rocBLAS solution override table kept in `0d491b964`, narrow FP16 WMMA projection sizing kept in `57d9a737e`, hi/lo BF16 WMMA router GEMM kept in `4014d58e7`, Q8_0 T16 short-batch iu8 WMMA kept in `9e0ef5282`). | Pick the next open item in the checklist (`small-n-bf16-mma-gemv`); record resolution evidence inline and update the board. |
| Inference-optimization corpus triage ([`INFERENCE-OPTIMIZATION-TRIAGE.md`](INFERENCE-OPTIMIZATION-TRIAGE.md)) | 894 techniques reviewed: 224 implemented, 155 candidates (4 P1, 56 P2, 95 P3), 25 rejected, 152 reference, 338 not applicable. Triage only; no engine changes. Companion data: `INFERENCE-OPTIMIZATION-TRIAGE.json`. | Start with a P1 in §4: segment-aware chat tokenization, batched full-vocab scan loops, hipBLASLt override table, or QSA tensor-core indexer scoring. Also pick up the single-model generalization table in §3. |
| Qwen3.8-27B UD-Q4_K_M speed, gfx1151 (no campaign doc) | Seed fix, batched prompt priming, 256-tile prefill GEMM and the three-row mixed pair are on `main`. MTP: natural prompts 20.8 → 21.8 tok/s, 4K prompt 2.8 → 3.6 tok/s. gufo (MIT) ports are approved for this lane. | `worklog/entries/20261129T190638.854631Z-lhl-qwen38-ud-speed-scoreboard-ecbf0c.md`. Next: Q3_K/IQ3_S in the 256-tile kernel (bit-exact); Q8_0 K/V and causal attention through WMMA (need the profile gate); fuse GDN preparation into the recurrence; close the gap in one-row mixed IQ4/Q4 decode (about 190 vs 230 GB/s). |
| NemoChonk gfx1151 speed ([`NEMOCHONK-OPTIMIZATION.md`](NEMOCHONK-OPTIMIZATION.md)) | Campaign plan seeded from the Crucible v0.51.3 and faf 2.1.0 source teardown; no implementation yet. | `worklog/entries/20261220T230030.485965Z-lhl-nemochonk-optimization-campaign-2c9ab9.md`. Start with Phase 0 baseline/gate freeze, then P0-1 packed trunk in §6. Comparator packs are not downloaded; see §5.1. |

### Active on `qwen4-35b-a3b`

| Campaign | State | Pick up from |
| --- | --- | --- |
| Qwen4-35B-A3B speed ([`QWEN4-35B-A3B-CAMPAIGN.md`](QWEN4-35B-A3B-CAMPAIGN.md)) | `fast` is 3.0–3.6× strict prefill and +2–4% decode; `production` is withheld on the mixed_ja_en category; the Q8 MTP sidecar is on disk but the loader is Flash-Next-only. | Lane 0 quality-gate bisect, then the 35B MTP contract; Lane B starts with a fresh `fast` prefill trace. |

### Parked on other branches

| Branch | State |
| --- | --- |
| `origin/inkling2-mini` | 363 commits not on `main` at the sync, branch last updated 2026-12-11. Inkling2-mini GGUF execution and production gate rows, with its own campaign docs. Merging the branch into `main` is still undecided. |
| `muse-glimmer` (worktree `../hipEngine-muse-glimmer`) | 8 commits not on `main` (DFlash exact-greedy, P6 measurements), plus uncommitted loader/runner edits. About 1,600 commits behind `main`. See [`MUSE-GLIMMER.md`](MUSE-GLIMMER.md). |
| `loom` | One commit not on `main`: AMD Loom research and a kernel-replacement feasibility check (`docs/reference/LOOM.md`). |

### Waiting on the lead

- Model sweep and disk capacity: `worklog/entries/20261115T091715.304391Z-lhl-model-sweep-294a6d.md`. Approve deleting non-runtime models (about 30G) and choose which missing test models to download. The full-suite result from that sweep was never recorded.
- Flash-Next production numerical drift in the long-context gate (c1 top-1 0.9865) predates the serving follow-up. It is tracked separately from [`QWEN38FN-SERVING-FOLLOWUP.md`](QWEN38FN-SERVING-FOLLOWUP.md).

### Marked `current` but idle

None of these documents has changed since November 10 or earlier. Re-check
each against `main` before you treat it as live: Muse Glimmer, Qwen3.8-27B
specdec, the two Flash-Next documents (gufo and serving follow-up), UD gfx1151
optimize2, the Gemma 4 26B-A4B set, gfx1100 concurrency2 MTP, OPTIMIZE-DENSE,
MLPerf edge, gufo optimization, and DMS selector.

## Index

Generated by `python3 scripts/docs/check_docs.py --write`.

<!-- BEGIN GENERATED: campaigns -->
| Document | Status | Owns |
| --- | --- | --- |
| [`AGENTIC-OPT.md`](AGENTIC-OPT.md) | closed | The A0-A6 gfx1100 board below and its quality-only ZBook. |
| [`AGENTIC-QUALITY2-SUITE.md`](AGENTIC-QUALITY2-SUITE.md) | closed | _TODO_ |
| [`AGENTIC-QUALITY2.md`](AGENTIC-QUALITY2.md) | closed | _TODO_ |
| [`BENCHMARK-FRESHNESS.md`](BENCHMARK-FRESHNESS.md) | current | Plan and acceptance criteria for structured benchmark evidence, freshness tracking, selective refresh planning, and generated benchmark tables. |
| [`CLEANUP-HISTORY.md`](CLEANUP-HISTORY.md) | current | One-time Git history cleanup scope, artifact preservation, rewrite validation and clone migration. |
| [`CONCURRENCY2-GFX1100-MTP-CN-PROMOTION.md`](CONCURRENCY2-GFX1100-MTP-CN-PROMOTION.md) | closed | _TODO_ |
| [`CONCURRENCY2-GFX1151-MTP-DYNAMIC-ADMISSION.md`](CONCURRENCY2-GFX1151-MTP-DYNAMIC-ADMISSION.md) | closed | _TODO_ |
| [`CONCURRENCY2-GFX1151-MTP-TUNING.md`](CONCURRENCY2-GFX1151-MTP-TUNING.md) | closed | _TODO_ |
| [`DMS-SELECTOR-FOLLOWUP.md`](DMS-SELECTOR-FOLLOWUP.md) | current | Follow-up evidence and reopening conditions for the closed DMS selector campaign. |
| [`DMS-SELECTOR-IMPROVEMENT.md`](DMS-SELECTOR-IMPROVEMENT.md) | current | Bounded DMS selector improvement campaign, experiment gates, execution punchlist, and inline results through closure. |
| [`DUODISCOVER.md`](DUODISCOVER.md) | current | Single-desktop comparison of standard and fidelity-checked optimization for Inkling Mini and Qwen4 across coding configurations. |
| [`GEMMA4-26B-A4B-OPTIMIZATION.md`](GEMMA4-26B-A4B-OPTIMIZATION.md) | current | Gemma 4 26B-A4B gfx1100 single-request optimization plan, measurement contract, candidate sequence, and completion criteria. |
| [`GEMMA4-26B-A4B-PUNCHLIST.md`](GEMMA4-26B-A4B-PUNCHLIST.md) | current | Gemma 4 26B-A4B gfx1100 kernel-family scoreboard against llama.cpp and the prefill, decode and MTP optimization punchlist. |
| [`GEMMA4-WMMA-CALIBRATION.md`](GEMMA4-WMMA-CALIBRATION.md) | current | The Gemma 4 router-class numerical calibration: stability rule, bar |
| [`GFX1100-GLIMMER-CITRI.md`](GFX1100-GLIMMER-CITRI.md) | current | gfx1100 Muse Glimmer 1.5 Citri comparison, experiment sequence and acceptance criteria. |
| [`GFX1100-SHAPE-AWARE-GEMV-CAMPAIGN.md`](GFX1100-SHAPE-AWARE-GEMV-CAMPAIGN.md) | closed | _TODO_ |
| [`GFX1151-TUNING-LANDSCAPE.md`](GFX1151-TUNING-LANDSCAPE.md) | closed | _TODO_ |
| [`GGUF-PREFILL-OPTIMIZATION.md`](GGUF-PREFILL-OPTIMIZATION.md) | closed | `SOL-R5` and the architecture-local gfx1100 optimization pass are |
| [`GGUF-Q3-OPT.md`](GGUF-Q3-OPT.md) | closed | The original profile and recommendations remain useful provenance, but they no. |
| [`GUFO-OPTIMIZATION.md`](GUFO-OPTIMIZATION.md) | current | The gufo source review, ranked adoption candidates, the DFlash2 adoption assessment, and the correctness-gated revisit queue for gfx1151/gfx1100 optimization work. |
| [`INFERENCE-OPTIMIZATION-EXECUTION.md`](INFERENCE-OPTIMIZATION-EXECUTION.md) | current | Execution checklist for the 155 inference-optimization triage candidates, ordered P1 -> P2 -> P3, with per-item resolution evidence, model/hardware coverage, and local model-cache policy. |
| [`INFERENCE-OPTIMIZATION-TRIAGE.md`](INFERENCE-OPTIMIZATION-TRIAGE.md) | current | Triage of the 894 techniques in ~/inference-optimization against hipEngine, ranked revisit candidates with implementation pointers, and framework-level generalization opportunities. |
| [`INKLING2-LONG-CONTEXT.md`](INKLING2-LONG-CONTEXT.md) | current | Inkling 2 Mini long-context production optimization decisions and paired W7900 comparisons. |
| [`INKLING2-MINI-GGUF-EXECUTION.md`](INKLING2-MINI-GGUF-EXECUTION.md) | current | Source comparison, implementation priorities, test recipes, and handoff criteria for the Inkling 2 Mini packed-GGUF optimization campaign. |
| [`INKLING2-MINI-LOOM-OPTIMIZATION.md`](INKLING2-MINI-LOOM-OPTIMIZATION.md) | current | Inkling 2 Mini performance campaign: same-checkpoint Loom comparison, external optimization leads, experiment order, and completion criteria. |
| [`LAGUNA-decode.md`](LAGUNA-decode.md) | closed | _TODO_ |
| [`LAGUNA-prefill.md`](LAGUNA-prefill.md) | closed | _TODO_ |
| [`LAGUNA.md`](LAGUNA.md) | closed | _TODO_ |
| [`LLAMACPP-HIP-PARITY.md`](LLAMACPP-HIP-PARITY.md) | closed | _TODO_ |
| [`MAIN-PATH-ARCHITECTURE-CLEANUP.md`](MAIN-PATH-ARCHITECTURE-CLEANUP.md) | closed | Bounded main-path cleanup campaign, Qwen GGUF ownership mapping, refactoring safety checks, and implementation order. |
| [`MAIN-PATH-OWNERSHIP-EVIDENCE.md`](MAIN-PATH-OWNERSHIP-EVIDENCE.md) | closed | Completed main-path cleanup ownership map, prerequisite decisions, and validation evidence for construction, admission refusal, and MTP upload lifetime. |
| [`MAPLE-PERF.md`](MAPLE-PERF.md) | closed | _TODO_ |
| [`MAPLE.md`](MAPLE.md) | closed | Maple-Preview is DeepGrove's approximately 20B-total / 1B-active. |
| [`MINICPM-O-55.md`](MINICPM-O-55.md) | current | Proposed MiniCPM-o 5.5 implementation sequence, reference fixtures and desktop integration checks. |
| [`MLPERF-EDGE-AGENTIC.md`](MLPERF-EDGE-AGENTIC.md) | current | Proposed hipEngine MLPerf Inference v6.1 Edge Agentic evaluation, fixed diagnostic subsets, comparison boundaries, and runtime budgeting. |
| [`MTP-CONCURRENCY2-DUAL-PROMOTION.md`](MTP-CONCURRENCY2-DUAL-PROMOTION.md) | closed | Promote a real Generation-2 / EngineService MTP scope independently for both:. |
| [`MTP-CONCURRENCY2-RECOVERY.md`](MTP-CONCURRENCY2-RECOVERY.md) | closed | _TODO_ |
| [`MTP-FIX.md`](MTP-FIX.md) | closed | _TODO_ |
| [`MTP-GFX1151-DEFAULT-SERVING.md`](MTP-GFX1151-DEFAULT-SERVING.md) | closed | The acceptance requirements, final repair status, validation tables, and limitations for the gfx1151 default MTP serving campaign. |
| [`MTP-LLAMACPP-PARITY.md`](MTP-LLAMACPP-PARITY.md) | closed | _TODO_ |
| [`MTP-PARO.md`](MTP-PARO.md) | closed | _TODO_ |
| [`MUSE-GLIMMER.md`](MUSE-GLIMMER.md) | current | Muse Glimmer 30B gfx1151 bring-up campaign: text/vision/DFlash implementation plan, correctness gates, and the pre-registered llama.cpp prefill+decode win condition. |
| [`NEMOCHONK-OPTIMIZATION.md`](NEMOCHONK-OPTIMIZATION.md) | current | NemoChonk gfx1151 optimization campaign: measured baseline, ranked work items with owner files and gates, measurement contract, and closure criteria. |
| [`OPTIMIZATION-FREEDOM.md`](OPTIMIZATION-FREEDOM.md) | current | January 2027 audit of optimization restrictions, evaluator migration, and handoff for the detached Hy4 searches. |
| [`OPTIMIZE-DENSE.md`](OPTIMIZE-DENSE.md) | current | 2026-05-18 (initial draft, all candidates `pending`) |
| [`OPTIMIZE-KERNEL-IQ-DENSE.md`](OPTIMIZE-KERNEL-IQ-DENSE.md) | closed | _TODO_ |
| [`OPTIMIZE-KERNEL-IQ2_XS.md`](OPTIMIZE-KERNEL-IQ2_XS.md) | closed | Status: gfx1100 optimization ledger for Laguna S 2.1 UD-Q2KXL. |
| [`OPTIMIZE.md`](OPTIMIZE.md) | closed | 2026-05-17 (reorganized as per-category candidate tables) |
| [`PARO-GGUF-MTP-TRANSFER.md`](PARO-GGUF-MTP-TRANSFER.md) | closed | _TODO_ |
| [`PLAN-OPTIMIZATION-HISTORY.md`](PLAN-OPTIMIZATION-HISTORY.md) | closed | Historical Laguna and related optimization log extracted from the product roadmap at 71cce20bd. |
| [`POST-REFACTOR-OPTIMIZATION.md`](POST-REFACTOR-OPTIMIZATION.md) | current | Post-refactor optimization campaign: which model-specific speedups to test elsewhere on gfx1151 and gfx1100, and how to tell whether they transfer. |
| [`CHAT.md`](PROCESS-EFFICIENCY/CHAT.md) | closed | Source discussion for the engineering efficiency campaign. |
| [`PLAN.md`](PROCESS-EFFICIENCY/PLAN.md) | current | Implementation plan for performance linting and engineering efficiency checks. |
| [`QWEN3.8-FLASH-NEXT-HALO-BOX-CAMPAIGN.md`](QWEN3.8-FLASH-NEXT-HALO-BOX-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN3.8-FLASH-NEXT-PERFORMANCE-CAMPAIGN.md`](QWEN3.8-FLASH-NEXT-PERFORMANCE-CAMPAIGN.md) | closed | "next" instructions below or the halo-box PF queue. |
| [`QWEN3.8-FLASH-NEXT-STRIX-HALO-SURVEY.md`](QWEN3.8-FLASH-NEXT-STRIX-HALO-SURVEY.md) | closed | Framework Desktop combined-default halo-box screen refreshed |
| [`QWEN3.8-FLASH-NEXT.md`](QWEN3.8-FLASH-NEXT.md) | closed | _TODO_ |
| [`QWEN35-08B-GFX1151-VULKAN-PARITY.md`](QWEN35-08B-GFX1151-VULKAN-PARITY.md) | closed | D08-C0-C2, D08-M1-M12, accepted D08-P1/P2/P4/P6/D3/D4/D3B/D5, and D08-scoped G1 completed 2026-08-14; fresh G2 parity failed, so G3 and D08-T1 remain blocked. The human-approved D08-X extension then r |
| [`QWEN36-27B-GGUF-7900XTX.md`](QWEN36-27B-GGUF-7900XTX.md) | closed | _TODO_ |
| [`QWEN36-27B-GGUF-CAMPAIGN.md`](QWEN36-27B-GGUF-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN36-35B-ZBOOK-GFX1151-CAMPAIGN.md`](QWEN36-35B-ZBOOK-GFX1151-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN36-35B-ZBOOK-PRODUCTION-NUMERICS.md`](QWEN36-35B-ZBOOK-PRODUCTION-NUMERICS.md) | closed | _TODO_ |
| [`QWEN38-27B-DFLASH2-CAMPAIGN.md`](QWEN38-27B-DFLASH2-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN38-27B-GFX1100-24GB-CAPACITY.md`](QWEN38-27B-GFX1100-24GB-CAPACITY.md) | closed | _TODO_ |
| [`QWEN38-27B-GFX1100-CONCURRENCY2-BETTER-MTP.md`](QWEN38-27B-GFX1100-CONCURRENCY2-BETTER-MTP.md) | current | _TODO_ |
| [`QWEN38-27B-GFX1100-TP2.md`](QWEN38-27B-GFX1100-TP2.md) | closed | _TODO_ |
| [`QWEN38-27B-GFX1151-CAMPAIGN.md`](QWEN38-27B-GFX1151-CAMPAIGN.md) | closed | Campaign closed 2026-08-17 at merged commit `20e5106da`. G1 |
| [`QWEN38-27B-SPECDEC-OPTIMIZATION-CAMPAIGN.md`](QWEN38-27B-SPECDEC-OPTIMIZATION-CAMPAIGN.md) | current | Qwen3.8-27B speculative-decode optimization plan: which Muse Glimmer wins transfer, and the DSpine/EAGLE-4 evaluation case against the shipping MTP and the rejected DFlash2. |
| [`QWEN38-GFX1100-C8-K3-CAMPAIGN.md`](QWEN38-GFX1100-C8-K3-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN38-GFX1151-BUILD-CAMPAIGN.md`](QWEN38-GFX1151-BUILD-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN38-GFX1151-MTP-SERVING-IMPROVEMENTS.md`](QWEN38-GFX1151-MTP-SERVING-IMPROVEMENTS.md) | closed | Review baseline: b6bbba448, 2026-09-17. |
| [`QWEN38-GFX1151-PARITY-CAMPAIGN.md`](QWEN38-GFX1151-PARITY-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN38-GFX1151-SCALING-CAMPAIGN.md`](QWEN38-GFX1151-SCALING-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN38-GFX1151-STRUCTURAL-DIFFERENTIAL-CAMPAIGN.md`](QWEN38-GFX1151-STRUCTURAL-DIFFERENTIAL-CAMPAIGN.md) | closed | _TODO_ |
| [`QWEN38-INT8-KV-CONTINUOUS.md`](QWEN38-INT8-KV-CONTINUOUS.md) | closed | _TODO_ |
| [`QWEN38-Q4KM-MTP-ACCEPTANCE.md`](QWEN38-Q4KM-MTP-ACCEPTANCE.md) | closed | The original version of this plan was built around an alleged 11.59-point. |
| [`QWEN38-Q4KM-MTP-SERVING.md`](QWEN38-Q4KM-MTP-SERVING.md) | closed | Qualify at most one narrow, honest public serving scope for the exact Qwen3.8. |
| [`QWEN38-STRIX-HALO-EXTERNAL-SURVEY.md`](QWEN38-STRIX-HALO-EXTERNAL-SURVEY.md) | closed | Many public Qwen3.8-27B implementations report impressive performance on. |
| [`QWEN38-UD-Q4KM-GFX11-CAMPAIGN.md`](QWEN38-UD-Q4KM-GFX11-CAMPAIGN.md) | closed | Read UD-QUANTS.md before execution. |
| [`QWEN38FN-GUFO-OPTIMIZATION.md`](QWEN38FN-GUFO-OPTIMIZATION.md) | current | The October 20 Flash-Next Gufo gap analysis and implementation campaign for prefill, decode, speculative execution, and concurrent serving. |
| [`QWEN38FN-SERVING-FOLLOWUP.md`](QWEN38FN-SERVING-FOLLOWUP.md) | current | Planned Flash-Next serving follow-up for prefill interference, batch host overhead, and shared MTP/AR execution. |
| [`QWEN4-35B-A3B-CAMPAIGN.md`](QWEN4-35B-A3B-CAMPAIGN.md) | current | The Qwen4-35B-A3B gfx1151 speed campaign: target set, current gap, ranked work plan, measurement protocol, and completion criteria. |
| [`QWEN4EXP-CONTEXT-CAPACITY.md`](QWEN4EXP-CONTEXT-CAPACITY.md) | closed | _TODO_ |
| [`QWEN4EXP-TOOLS-GRAMMAR.md`](QWEN4EXP-TOOLS-GRAMMAR.md) | closed | The Qwen4Exp generator now owns its chat protocol. |
| [`RADEON-ENGINE-OPTIMIZATION.md`](RADEON-ENGINE-OPTIMIZATION.md) | current | Source review of Caldera, Krater, Pyroclast and Carnelian and the experiments they motivate for Qwen4 on gfx1100 and NemoChonk on gfx1151. |
| [`REASONING-CONTROLS.md`](REASONING-CONTROLS.md) | current | Audit, decided policy and validation process for standard reasoning on/off/level controls across served chat models; per-model profiles, mapping matrix, verification status and documentation scope. |
| [`SHARED-EXECUTION-ARCHITECTURE.md`](SHARED-EXECUTION-ARCHITECTURE.md) | current | W7900 shared execution experiments, integration checks and Strix Halo handoff using Inkling 2 Mini. |
| [`SPECDEC2-GFX1100.md`](SPECDEC2-GFX1100.md) | closed | _TODO_ |
| [`SPECDEC2-PERF-GFX1100.md`](SPECDEC2-PERF-GFX1100.md) | closed | _TODO_ |
| [`SPECDEC2-PERF.md`](SPECDEC2-PERF.md) | closed | _TODO_ |
| [`UD-GFX1151-OPTIMIZE.md`](UD-GFX1151-OPTIMIZE.md) | closed | _TODO_ |
| [`UD-GFX1151-OPTIMIZE2.md`](UD-GFX1151-OPTIMIZE2.md) | current | The zbook / Radeon 8060S (gfx1151) UD-versus-plain Q4_K_M parity hypotheses, the paired A/B protocol that adjudicates them, and the two recorded root-cause fixes this campaign executes |
| [`UD-MAIN-INTEGRATION.md`](UD-MAIN-INTEGRATION.md) | closed | All 236 UD commits were rebased onto main at d26cd792f. |
| [`UD-OPTIMIZED-ROUTE-PLAN.md`](UD-OPTIMIZED-ROUTE-PLAN.md) | closed | _TODO_ |
| [`UD-QUANTS-REPRO.md`](UD-QUANTS-REPRO.md) | closed | _TODO_ |
| [`UD-QUANTS.md`](UD-QUANTS.md) | closed | U0 complete; CPU IQ3_S/IQ2_S decoders and synthetic/real-row oracles |
| [`EXECUTION-DECISION-POSTMORTEM.md`](refactor/EXECUTION-DECISION-POSTMORTEM.md) | closed | Execution-decision refactor outcomes, defect inventory and lessons for regression prevention. |
| [`EXECUTION-DECISION-REFACTOR.md`](refactor/EXECUTION-DECISION-REFACTOR.md) | closed | Locality, runtime diagnostics, work order and regression readiness for refactoring execution decisions without losing production speed or quality. |
| [`HOST-SCALING.md`](refactor/HOST-SCALING.md) | current | Campaign K sequence, initial evidence and acceptance checks for avoidable linear and superlinear host work. |
| [`PREFIX-OWNERSHIP.md`](refactor/PREFIX-OWNERSHIP.md) | current | Campaign L sequence, inventory of prompt reuse and the tests that close it. |
<!-- END GENERATED: campaigns -->
