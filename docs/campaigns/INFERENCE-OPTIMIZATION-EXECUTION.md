---
status: current
owns: Execution checklist for the 155 inference-optimization triage candidates, ordered P1 -> P2 -> P3, with per-item resolution evidence, model/hardware coverage, and local model-cache policy.
---
# Inference-optimization candidate execution

Status: 2026-12-20. Working checklist for the 155 candidates in
[`INFERENCE-OPTIMIZATION-TRIAGE.md`](INFERENCE-OPTIMIZATION-TRIAGE.md) §4.
Triage source: `INFERENCE-OPTIMIZATION-TRIAGE.json` (894 rows). Loop:
`inference-optimization/candidates-20261220` (`punchlist`, metric
`open_or_partial_items`, lower is better).

## Rules

- Work items in checklist order: P1 in the triage's suggested practical
  sequence, then P2 in §4.2 document order, then P3 in §4.3 document order.
- Before implementing, re-read the triage row and corpus source and confirm
  the current `main` source still matches the triage pointers.
- Implement generic, capability-gated mechanisms across models, backends and
  quants with exact fallbacks; never gate on model identity. Test on every
  locally available affected model and record the models exercised.
- Kept changes need the operator gate (kernel changes), targeted tests,
  `LLM.generate()`/`hipengine serve` route confirmation, and the model-quality
  gate on promotion. Rejections get one row in `benchmarks/EXPERIMENTS.md`.
- Mark `- [x]` when the item has a recorded resolution (implemented/tested/
  kept, or rejected with evidence). Mark `- [~]` when blocked or partial and
  include the missing capability and the command/artifact that clears it.
  `open_or_partial_items` counts `[ ]` plus `[~]`.
- Each resolved item gets an indented `Resolution:` line under it (date,
  disposition, affected models, evidence, generalization, commit).

## Host, hardware, and model cache

- Host: `zbook`, Ryzen AI MAX+ 395 / Radeon 8060S, `gfx1151` only (no
  `gfx1100` or CUDA). Local `/` has ~6 GiB free; local models live in
  `/models/gguf/` and `~/.cache/huggingface/hub/`.
- Shared cache: `~/gfx1151-models` (sshfs `gfx1151.local:/models`,
  3.3 TiB free). It holds Qwen4-35B-A3B UD-Q4_K_XL + MTP + mmproj,
  Muse-Glimmer-1.5-30B UD-Q4_K_XL + dflash + mmproj, Ornith-1.5-35B Q4_K_M,
  Qwen3.8-27B Q4_K_M, Qwen3.6-35B-A3B UD-Q4_K_M/Q4_K_M, Flash-Next
  UD-Q4_K_XL, Gemma4 26B-A4B UD-Q4_K_XL, Qwen3.6 PARO MTP BF16, and a Laguna
  tokenizer. A background rsync from `zbook` (`~/.cache/huggingface/hub/` and
  `~/models/oi7-qwen38-native-xl/`) is filling `/models/hf-hub/` and
  `/models/gguf/oi7-qwen38-native-xl/`; zbook Wi-Fi transfer is ~11 MB/s.
- Direct sshfs reads are ~11 MB/s: use the shared mount as the durable cache,
  not as the working load path for large models. Copy a model to local disk
  before repeated runs; clear local duplicates only after verifying the copy
  on the share and never touch artifacts used by other active loops (notably
  `/models/gguf/nace-ai-Hy4-flash-Q4_K_M` for `hy4-flash`).
- Additional missing artifacts are downloaded on `gfx1151.local` directly to
  `/models/...` by the run-owned helper
  `.multiloop/active/inference-optimization/candidates-20261220/fetch_models.sh`
  (background task), then copied locally only when needed.
- Locally available on zbook: Qwen3.8-27B dense (`Q4_K_M`, `Q4_K_S`,
  `UD-Q4_K_M`, `UD-Q4_K_S`, native XL v1/v2), Qwen3.6-35B-A3B `UD-Q4_K_M`
  (+ PARO-packed and drafters in HF cache), Qwen3.8-Flash-Next `UD-Q4_K_XL`
  (+ MTP/mmproj), Gemma4-arch `shisa-de-2.1` / `chotto-e4b`, Hy4 Flash
  `Q4_K_M`; non-LLM caches include EVIE, VibeVoice, YuE2, TimesFM, MinerU,
  GLM-OCR, Moonshine.
- If an item needs a model or artifact not present on zbook or the share, mark
  `[~]` with the missing artifact and clearing command, and queue it in the
  fetch helper.

## Checklist (155 candidates)

### P1 (4)

- [x] `segment-aware-chat-template-tokenization` — Exact chat-template port with segment-aware tokenization (control-token anti-injection) (P1, serving-system; `techniques/serving-system/segment-aware-chat-template-tokenization.md`)
  - Resolution: 2026-12-20, kept. Added shared `hipengine/chat/segments.py` (`render_chat_prompt_segments` + `RenderedChatPrompt` carrying authoritative token ids), wired into the server model-protocol render path (`hipengine/server/api.py`), generic Qwen-style renderer, Gemma4 `tokenize_chat`, and all GGUF tokenizers based on `Qwen35GGUFTokenizer` (`Qwen35`/`Qwen3.8`, `Qwen4Exp`/Flash-Next, `Laguna`, `MuseGlimmer`, `Hy4`, `Gemma4`) via an ordinary-text encoder view (`allow_special=False`) and longest-first added-token detection. Template spans keep special-token matching; message content, tool definitions, tool-call JSON values and keys (including malformed JSON argument strings) are encoded as ordinary text. Ordinary inputs return the original flat string/token path unchanged, so prefix-cache token ids stay exact; raw `/tokenize` semantics are unchanged. Probes align rendered data spans, including content-triggered template branches, and fall back to the flat path if alignment cannot be proven. Evidence: `tests/test_unit_chat_segment_tokenization.py` (normal parity, literal control tokens, template branches, tool schema/call keys and values, real Qwen4Exp template, server precomputed token ids), targeted chat/tokenizer/server tests, full unit tier (`pytest -q`, all pass), and real tokenizer round-trips on Qwen3.8-27B, Qwen3.8-Flash-Next, Gemma4 `shisa-de-2.1`, Hy4 Flash and Muse Glimmer (decode(token_ids) == rendered text; injected special-token counts drop to template-only); real `hipengine serve` request on Qwen3.5-0.8B Q4_K_M returned `prompt_tokens=26` matching the segment-aware offline count (flat count 18), `tokenize_ms=0.0`, and route `gguf_packed_ar_server_decode`. Generalized through shared tokenizer base and server protocol; no model-identity gate. Commit: `85ffc7f7f`.
- [x] `unrolled-strided-vocab-loops-batched-loads` — Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels (P1, low-level-gpu; `techniques/low-level-gpu/unrolled-strided-vocab-loops-batched-loads.md`)
  - Resolution: 2026-12-20, kept. Added an ordered four-way strided scan helper and applied it to full-vocabulary loops across shared sampler kernels (`sampler.hip`: top-k/top-p/min-p, temperature softmax, top-logprobs, `apply_processors` copy), LM-head argmax/top-k kernels (`lm_head.hip`), speculative `dflash2_top16` and `sampled_accept_row_stats`, Moonshine fp16 argmax, and NemoChonk `argmax_f32`/`screen_seed`. Loads are issued four at a time before the original ordered body, preserving per-thread FP accumulation and tie order; no model-identity gate. Evidence on gfx1151: microbench sampler top-k 2.54 -> 2.24 ms, `apply_processors` 0.37 -> 0.12 ms, top-p 31.4 -> 25.6 ms, `dflash2_top16` 1.50x, `sampled_accept` 2.72x, `moonshine_argmax` 2.65x, `nemochonk_argmax` 2.40x/1.97x; Qwen3.5-0.8B Q4_K_M `LLM.generate()` (32-token prompt, 64 new tokens, 5 repeats) top_k 1027.8 -> 989.6 ms (-3.9%), top_k + repetition penalty 1054.1 -> 1001.9 ms (-5.2%), identical generated text; 84 targeted GPU sampler/lm_head/speculative/glue/NemoChonk tests pass, including distribution numerical envelope and host-order processors. ISA confirms four consecutive `global_load_b32` loads in the sampler binary. Model-quality gate tooling could not run on locally feasible Qwen3.5/Gemma4 generators (no `render_chat_prompt`/single-request runner); operator checks and baseline output identity pass, and exact-order arithmetic is unchanged. Commit: `a17acb25a`.
- [x] `hipblaslt-tuning-override-table` — hipBLASLt per-shape tuning override table for decode batch sizes (P1, gemm-gemv; `techniques/gemm-gemv/hipblaslt-tuning-override-table.md`)
  - Resolution: 2026-12-20, kept. Added a schema-validated versioned table (`hipengine/core/hipblaslt_tuning.py` + `hipengine/core/hipblaslt_tuning.json`) keyed by gfx arch, CU count, hipBLASLt version, shape, dtypes and workspace ceiling; entries store the 16-byte `hipblasLtMatmulAlgo_t` data and are accepted only when the running library returns the same algorithm, with fallback to `FAST_ALGORITHM_INDEX`/heuristic order. Added `scripts/hipblaslt_tune.py` (C-API candidate enumeration, GPU-event timing with rotating buffers and 64 MiB flush, winner validation, >=5% gain threshold) and tuned 134 production descriptors across VibeVoice Qwen2, YuE2 AR/NAR, Q6 planar and Laguna F16 shapes; shipped table has 65 gfx1151/40-CU/hipBLASLt-100500 entries. Wired VibeVoice `_prepare_lt` and Q6 planar full-GEMM to `fast_algorithm()` (replacing first-heuristic selection), Laguna F16 to `tuned_algorithm()` outside its quality schedule, and YuE2 already uses `fast_algorithm()`. Evidence on gfx1151: VibeVoice Qwen2 batched prefill 316.76 -> 116.04 ms (2.73x) with all 12 runner parity tests passing; Q6 planar full-GEMM 512x17408x5120 21.15 -> 6.49 ms (3.26x); YuE2 AR 64-row prefill 162.94 -> 150.99 ms (-7.3%), 512/1299 rows unchanged; Qwen3.8-27B Q4_K_M `LLM.generate()` unchanged (route does not call hipBLASLt); all 65 table entries pass GPU operator checks (rel_l2 <= 2e-3 vs default, float64 subset) and Laguna F16 GPU tests pass. No model-quality gate claim for non-LLM routes; no gfx1100 entries until tuned there. Commit: `fb03e8cc1`.
- [x] `sparse-indexer-tensor-core-scoring` — Sparse-attention indexer scoring on tensor cores (P1, attention-kernels; `techniques/attention-kernels/sparse-indexer-tensor-core-scoring.md`)
  - Resolution: 2026-12-20, kept for prefill. Added a wave32 FP16-WMMA prefill QSA block scorer (`wmma_f16_rows`): 32 queries x 4 index heads per CTA, each 16-block pooled-key tile staged once in LDS as FP16, FP32 WMMA accumulation, per-head ReLU, parent head-tree sum and `rsqrt(128)` scale in FP32. Wired the Qwen4Exp prefill direct-selection path to it; the exact FP32 rows/tiled kernels remain the parity/fallback owners, and decode/batch per-row scoring stays exact FP32 (single-query tile underfill and selection arithmetic). Evidence on gfx1151: kernel microbench q=512 at 16K/32K/64K tokens 1.570/3.071/8.516 -> 0.224/0.423/1.169 ms (7.0x/7.3x/7.3x); q=256 12.4-13.7x; q=16/64/1024 2.6-47.7x; 4K/8K tokens are dense for QSA (budget 2048 blocks), sparse scoring starts above 8K. Selection agreement vs exact FP32 (budget 2048, rows=64, blocks=4096/16384, operand std 0.2-1.0): min overlap 2046/2048, mean 2047.5-2047.9/2048; score max abs error 1.0e-4 to 2.7e-3, all finite. Real Qwen3.8-Flash-Next (qwen4exp, 48 layers, 12 QSA layers, 4x128 indexer): `quality_gate.py --no-retrieval --repeats 2` PASS, ΔNLL +0.000294 over 3235 tokens, category max |ΔNLL| 0.00595, top-1 agreement 0.9904 (diagnostic), repeats exact; retrieval gate 8192 tokens exact answer `VIOLET-7391`, `retrieval_exact=true`, repeat/isolation exact, CPU index oracle `exact_positions=true` (score mean abs 3.40e-4, max 1.73e-3, cutoff margin 3.43e-4); retrieval gate 16384 index-only `exact_positions=true`, 0 mismatches (score mean abs 3.34e-4, max 1.90e-3, cutoff margin 4.11e-4). 54 targeted GPU tests pass including 16 new WMMA tests. Limitation: Qwen4-35B GGUF is only on the gfx1151 sshfs cache (10.4 MB/s measured, ~1 h load), so no Qwen4-35B full-prefill A/B; Qwen3.8-Flash-Next shares the qwen4exp architecture and QSA geometry/budget. Commit: `7f294ccba`.

### P2 (56)

- [x] `int8-gqa-decode-attention` — INT8 QK and PV GQA decode attention (P2, attention-kernels; `techniques/attention-kernels/int8-gqa-decode-attention.md`)
  - Resolution: 2026-12-20, kept. Added split-K INT8-WMMA GQA decode kernels for 16Q/2KV/D256 and 24Q/4KV/D256 with base and fused BF16/FP16 gate variants (`wmma_i8_gqa_splitk_spans`, `wmma_i8_gqa_splitk_gate_{bf16,fp16}_spans`); per-row Q INT8, wave32 INT8 WMMA QK/PV with INT32 accumulators and FP32 rescale, FP32 per-split softmax, V per-token scale folded into P before P quantization. Qwen35 GGUF INT8 decode gate dispatch selects the WMMA gate variant at `chunk_size <= 512` (production 256) with the scalar `gqa_splitk_*` leaves retained as the registered fallback/strict parity. Evidence on gfx1151: operator parity 16/2 and 24/4, contexts 300-4097, chunk 128/192/256: relative RMS vs scalar INT8 0.33-0.35%, max abs <=1.78e-4, declared-quantization reference relative L2 8.84e-8/1.12e-7, max abs <=7.45e-9, all finite; extended 4K-64K chunk-256 screen 0.38-0.44% relative RMS. Real Qwen3.6-35B-A3B UD-Q4_K_M `LLM.generate()` with explicit `int8_per_token_head`: 70 WMMA gate calls, 0 scalar gate calls over 8 tokens; gold-text gate PASS, delta NLL +0.000967 nats/token, PPL ratio 1.000967, category max +0.00377, repeats bit-equal, all finite (mean KL 0.00268, top-1 0.9858 diagnostics). 134 targeted GPU/unit tests and 112 Qwen3.8 INT8 unit tests pass. Limitations: long-context retrieval not run (no Qwen35 renderer/KV hook in the standard retrieval gate; source also unmeasured); Qwen3.8-27B (24/4) on gfx1151 uses BF16 mirrors under the rejected no-mirror capability so its 24/4 geometry is operator-tested rather than runtime-exercised; WMMA is non-exact arithmetic by construction. Commit: `ce0f323c2`.
- [x] `two-token-per-cta-longest-tiles-first-prefill-gqa` — 2-token-per-CTA GQA=16 prefill attention with longest-tiles-first CTA scheduling (P2, attention-kernels; `techniques/attention-kernels/two-token-per-cta-longest-tiles-first-prefill-gqa.md`)
  - Resolution: 2026-12-20, kept. hipEngine already had the 2-token/GQA-packed prefill half; reversed query-block/row CTA mapping so the highest query group (longest causal prefix) launches first and short early blocks backfill the tail wave, with per-block addressing/arithmetic unchanged (bit-identical outputs). Applied to `flash_prefill_wmma` query blocks; `qwen4_exp_qsa_wmma` dense and packed sparse query groups (keeping adjacent KV-head CTAs paired); `muse_glimmer_flash_prefill` single/multi-token blocks only for full-causal `window <= 0` (SWA blocks walk a nearly constant window and keep forward order); `dense_flash_prefill` row blocks; and the Qwen35 native prefill row kernels (`fp16`, `bf16`, `int8_groupwise`, `int8_flash`, `tree_fp16`, `varlen_fp16`) plus the INT8-WMMA prefill query tile. Evidence on gfx1151: kernel A/B medians with 22/22 cases bit-identical: `flash_prefill_wmma` 512/1024/2048/4096 1.29x/1.17x/1.11x/1.06x; QSA dense 24h 1.03-1.09x; Muse ST 1.03-1.09x and MT 1.04-1.23x full causal; `dense_flash_prefill` 1.03-1.04x; paged INT8-WMMA prefill 1.02-1.11x; QSA sparse 0.98-1.02x. Real `LLM.generate_detailed` prefill A/B with same token IDs: Qwen3.6-35B-A3B UD-Q4_K_M BF16 `flash_prefill_wmma` route neutral within ~2% at 661-4651 tokens; Qwen3.8-Flash-Next UD-Q4_K_XL QSA-WMMA route neutral within ~1% at 661-2371 tokens (24 QSA build calls confirmed); Qwen3.5-0.8B-Q4_K_M native BF16 prefill route (AOTriton disabled to isolate native) +3.2% at 661 tokens and +1.3% at 1231 tokens, neutral elsewhere within noise, token ids/text equal. 120 targeted GPU/unit tests pass including a new Muse causal reference test for both scheduling branches. Limitations: gfx1100 unavailable; Muse Glimmer 30B is shared-sshfs-only (kernel microbench + tests, no full-model A/B); full-prefill wins on Qwen3.6/Flash-Next are below noise because attention is a small share of those MoE prefill paths; paged INT8-WMMA prefill is opt-in (`HIPENGINE_GGUF_INT8_PREFILL_KERNEL=wmma`, 24/4) and microbenchmarked rather than full-model routed; block-scheduler order is not guaranteed and measured medians carry ~1-4% noise. Commit: `58a13e827`.
- [ ] `cublaslt-offline-algorithm-search` — Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans (P2, gemm-gemv; `techniques/gemm-gemv/cublaslt-offline-algorithm-search.md`)
- [ ] `decode-gemv-split-k-sizing` — Split-K factor sizing for decode GEMVs (per architecture, per launch wave count) (P2, gemm-gemv; `techniques/gemm-gemv/decode-gemv-split-k-sizing.md`)
- [ ] `exact-fp32-router-bf16-hi-lo-split` — Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores (P2, gemm-gemv; `techniques/gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md`)
- [ ] `int8-mma-small-batch-verify-gemm` — INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches (P2, gemm-gemv; `techniques/gemm-gemv/int8-mma-small-batch-verify-gemm.md`)
- [ ] `small-n-bf16-mma-gemv` — Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K) (P2, gemm-gemv; `techniques/gemm-gemv/small-n-bf16-mma-gemv.md`)
- [ ] `software-prefetch-next-k-step` — Software prefetch of the next K step's activations and quant blocks in quantized GEMM/GEMV (P2, gemm-gemv; `techniques/gemm-gemv/software-prefetch-next-k-step.md`)
- [ ] `rocm-host-memory-reclaim-and-queue-pitfalls` — ROCm host-memory and queue pitfalls for offload engines on consumer Radeons (P2, hardware-os; `techniques/hardware-os/rocm-host-memory-reclaim-and-queue-pitfalls.md`)
- [ ] `expanded-image-prefix-cache-keys` — Image-aware prefix caching with expanded visual spans (P2, kv-cache; `techniques/kv-cache/expanded-image-prefix-cache-keys.md`)
- [ ] `multi-session-prefix-cache-host-parking` — Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return (P2, kv-cache; `techniques/kv-cache/multi-session-prefix-cache-host-parking.md`)
- [ ] `fused-gated-attention-call` — One fused kernel per gated-attention call (QK-norm, RoPE, FP8 KV write, split-KV attention, merge, norm-gate) (P2, launch-fusion; `techniques/launch-fusion/fused-gated-attention-call.md`)
- [ ] `gdn-in-kernel-prefix-snapshot` — In-kernel GDN prefix-cache snapshot at chunk boundaries (P2, linear-attention-ssm; `techniques/linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md`)
- [ ] `replay-ssm-verify-rollback` — ReplaySSM: read-only recurrent state during verify, replay accepted tokens (P2, linear-attention-ssm; `techniques/linear-attention-ssm/replay-ssm-verify-rollback.md`)
- [ ] `atomics-off-lockstep-path` — Keep global atomics and work claims off the lockstep warp (P2, low-level-gpu; `techniques/low-level-gpu/atomics-off-lockstep-path.md`)
- [ ] `branch-free-loads-before-branches` — Issue loads before any branch; branch-free selects (P2, low-level-gpu; `techniques/low-level-gpu/branch-free-loads-before-branches.md`)
- [ ] `relaxed-poll-single-acquire` — Relaxed counter retries with one acquire on success (P2, low-level-gpu; `techniques/low-level-gpu/relaxed-poll-single-acquire.md`)
- [ ] `release-atomic-instead-of-threadfence` — Minimize fences: CTA barrier plus one release atomic instead of __threadfence (P2, low-level-gpu; `techniques/low-level-gpu/release-atomic-instead-of-threadfence.md`)
- [ ] `template-trip-count-instead-of-predicated-mma` — Template the per-item tile count instead of if(i<n) around MMA (P2, low-level-gpu; `techniques/low-level-gpu/template-trip-count-instead-of-predicated-mma.md`)
- [ ] `aa-calibrated-keep-rule` — A/A-calibrated keep rule with memory-placement pads (P2, methodology; `techniques/methodology/aa-calibrated-keep-rule.md`)
- [ ] `correctness-soak-failure-rate` — Correctness soak tests to estimate official failure rate (P2, methodology; `techniques/methodology/correctness-soak-failure-rate.md`)
- [ ] `cross-publisher-eval-scale-normalization` — Cross-score published quants on one eval scale (P2, methodology; `techniques/methodology/cross-publisher-eval-scale-normalization.md`)
- [ ] `early-eot-output-gate` — Per-request early-EOT output gate vs stock (P2, methodology; `techniques/methodology/early-eot-output-gate.md`)
- [ ] `gdn-output-gate-type-from-checkpoint` — Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU) (P2, methodology; `techniques/methodology/gdn-output-gate-type-from-checkpoint.md`)
- [ ] `perf-regression-check-per-gpu-baselines` — Quick perf regression check against per-GPU baselines (P2, methodology; `techniques/methodology/perf-regression-check-per-gpu-baselines.md`)
- [ ] `position-bucketed-long-context-kl` — Per-position / long-window KL with domain breakdown and bootstrap CIs (P2, methodology; `techniques/methodology/position-bucketed-long-context-kl.md`)
- [ ] `engram-prefill-chunk-dedup-and-prefetch` — Engram prefill: per-chunk row dedup and chunk-start prefetch (P2, model-specific; `techniques/model-specific/engram-prefill-chunk-dedup-and-prefetch.md`)
- [ ] `low-rank-hyper-connection-tensor-core-kernels` — Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M) (P2, model-specific; `techniques/model-specific/low-rank-hyper-connection-tensor-core-kernels.md`)
- [ ] `heaviest-first-atomic-moe-work-queue` — Heaviest-first atomic MoE work queue (P2, moe; `techniques/moe/heaviest-first-atomic-moe-work-queue.md`)
- [ ] `per-expert-token-tile-selection` — Per-expert token-tile width selection in grouped MoE (P2, moe; `techniques/moe/per-expert-token-tile-selection.md`)
- [ ] `nccl-free-allreduce-via-mapped-host-memory` — NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs (P2, multi-gpu; `techniques/multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md`)
- [ ] `tensor-parallel-tp2-over-pcie` — Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4) (P2, multi-gpu; `techniques/multi-gpu/tensor-parallel-tp2-over-pcie.md`)
- [ ] `avoid-slow-libm-and-fp64-in-hot-kernels` — Avoiding slow libm transcendentals and FP64 in hot kernels (P2, numerics; `techniques/numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md`)
- [ ] `fold-softmax-scale-log2e-into-scores` — Folding sm_scale and log2(e) into Q or scores for ex2-based softmax (P2, numerics; `techniques/numerics/fold-softmax-scale-log2e-into-scores.md`)
- [ ] `tf32-error-bound-rescore-topk` — Two-pass TF32 block scoring with error-bound rescoring near the top-k cutoff (P2, numerics; `techniques/numerics/tf32-error-bound-rescore-topk.md`)
- [ ] `background-page-cache-prewarm-mmapped-tables` — Background page-cache pre-warm of large mmapped tables (P2, offload-memory; `techniques/offload-memory/background-page-cache-prewarm-mmapped-tables.md`)
- [ ] `vision-tower-host-streaming` — Vision tower weights in pinned host RAM, streamed to the GPU block by block (P2, offload-memory; `techniques/offload-memory/vision-tower-host-streaming.md`)
- [ ] `flat-token-budget-continuous-batching` — Flat token-budget continuous batching step (P2, prefill-batching; `techniques/prefill-batching/flat-token-budget-continuous-batching.md`)
- [ ] `shared-prefix-dedup-in-prefill-cohort` — Shared-prefix dedup inside a prefill batch (P2, prefill-batching; `techniques/prefill-batching/shared-prefix-dedup-in-prefill-cohort.md`)
- [ ] `unread-last-layer-skip-breakable-cuda-graph` — Unread last-layer skip via conditional segments in breakable prefill CUDA graphs (P2, prefill-batching; `techniques/prefill-batching/unread-last-layer-skip-breakable-cuda-graph.md`)
- [ ] `fp8-weight-only-pow2-row-scales-amd` — FP8 weight-only with power-of-two per-row scales on AMD (P2, quant-weights; `techniques/quant-weights/fp8-weight-only-pow2-row-scales-amd.md`)
- [ ] `lossless-12bit-bf16-weight-codec` — Lossless fixed-length 12-bit BF16 weight codec (P2, quant-weights; `techniques/quant-weights/lossless-12bit-bf16-weight-codec.md`)
- [ ] `radix-select-topk-topp-threshold` — Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max (P2, sampling; `techniques/sampling/radix-select-topk-topp-threshold.md`)
- [ ] `sparse-penalties-logit-bias-single-pass` — Penalties, logit_bias and grammar masks applied sparsely in one logits pass (P2, sampling; `techniques/sampling/sparse-penalties-logit-bias-single-pass.md`)
- [ ] `structured-output-grammar-masks-llguidance` — Structured output via llguidance masks computed per row on CPU cores and applied on GPU (P2, sampling; `techniques/sampling/structured-output-grammar-masks-llguidance.md`)
- [ ] `fast-load-time-weight-repack` — Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops) (P2, serving-system; `techniques/serving-system/fast-load-time-weight-repack.md`)
- [ ] `fast-readiness-signaling` — Fast readiness signaling: ready file, HTTP availability, front door from container start (P2, serving-system; `techniques/serving-system/fast-readiness-signaling.md`)
- [ ] `cost-model-per-step-draft-length` — Per-step draft/verify length from acceptance estimate and profiled cost curve (P2, speculative; `techniques/speculative/cost-model-per-step-draft-length.md`)
- [ ] `draft-kv-in-target-swa-slots` — Store the speculative draft model's KV in the target's sliding-window slots (P2, speculative; `techniques/speculative/draft-kv-in-target-swa-slots.md`)
- [ ] `fused-sharded-draft-head-topk` — Fused and vocab-sharded draft-head argmax/top-k reduction (P2, speculative; `techniques/speculative/fused-sharded-draft-head-topk.md`)
- [ ] `greedy-accept-sync-elimination` — Remove per-step host sync and broadcast of greedy accept results (P2, speculative; `techniques/speculative/greedy-accept-sync-elimination.md`)
- [ ] `on-device-single-graph-spec-accept` — Single-CUDA-graph full speculative step with on-device lossless rejection sampling and KV injection (P2, speculative; `techniques/speculative/on-device-single-graph-spec-accept.md`)
- [ ] `suffix-automaton-shadow-view-drafting` — Suffix-automaton drafting over JSON-escaped and diff shadow views (P2, speculative; `techniques/speculative/suffix-automaton-shadow-view-drafting.md`)
- [ ] `token-tree-verification` — Token-tree verification over drafter top-k (DDTree) (P2, speculative; `techniques/speculative/token-tree-verification.md`)
- [ ] `verify-block-length-at-tile-stairs` — Pick the verify block length at the kernels' tile stairs (16 and 21 query tokens), and budget its graph memory (P2, speculative; `techniques/speculative/verify-block-length-at-tile-stairs.md`)
- [ ] `verify-rows-in-weight-bound-regime` — Spend spare weight-bound step capacity on verify rows (P2, speculative; `techniques/speculative/verify-rows-in-weight-bound-regime.md`)

### P3 (95)

- [ ] `attention-prologue-load-hoisting` — One-pass attention prologue: issue every sequence-independent load at kernel entry (P3, attention-kernels; `techniques/attention-kernels/attention-prologue-load-hoisting.md`)
- [ ] `indexer-block-scorer-queries-in-registers` — Indexer block scorer with verify-window queries held in registers (P3, attention-kernels; `techniques/attention-kernels/indexer-block-scorer-queries-in-registers.md`)
- [ ] `int8-qk-sageattention-prefill` — SageAttention-style INT8 QK prefill attention (P3, attention-kernels; `techniques/attention-kernels/int8-qk-sageattention-prefill.md`)
- [ ] `interior-tile-mask-elision` — Interior-tile classification and bounds-form masking (P3, attention-kernels; `techniques/attention-kernels/interior-tile-mask-elision.md`)
- [ ] `one-round-parallel-split-merge` — One-round split merge with all partial loads issued together (P3, attention-kernels; `techniques/attention-kernels/one-round-parallel-split-merge.md`)
- [ ] `sparse-indexer-reuse-across-draft-steps` — Reuse sparse-attention indexer selections across MTP draft steps (P3, attention-kernels; `techniques/attention-kernels/sparse-indexer-reuse-across-draft-steps.md`)
- [ ] `stream-k-flat-key-partition` — Stream-K / LeanAttention flat equal-work key partition across the batch (P3, attention-kernels; `techniques/attention-kernels/stream-k-flat-key-partition.md`)
- [ ] `coded-weight-exception-correction` — Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue (P3, gemm-gemv; `techniques/gemm-gemv/coded-weight-exception-correction.md`)
- [ ] `in-gemm-last-cta-split-k-reduce` — In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter (P3, gemm-gemv; `techniques/gemm-gemv/in-gemm-last-cta-split-k-reduce.md`)
- [ ] `interleaved-small-batch-mmvq-per-arch-tables` — Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables (P3, gemm-gemv; `techniques/gemm-gemv/interleaved-small-batch-mmvq-per-arch-tables.md`)
- [ ] `lossless-12bit-coded-bf16-gemv` — Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs (P3, gemm-gemv; `techniques/gemm-gemv/lossless-12bit-coded-bf16-gemv.md`)
- [ ] `pad-m-to-dodge-cublas-cliff` — Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff (P3, gemm-gemv; `techniques/gemm-gemv/pad-m-to-dodge-cublas-cliff.md`)
- [ ] `pretransposed-nn-weight-layout-cublas` — Pretransposed NN weight layout for cuBLASLt plans (P3, gemm-gemv; `techniques/gemm-gemv/pretransposed-nn-weight-layout-cublas.md`)
- [ ] `stream-k-and-tile-stealing` — Stream-K and tile-stealing load balancing for GEMM/GEMV tails (P3, gemm-gemv; `techniques/gemm-gemv/stream-k-and-tile-stealing.md`)
- [ ] `two-rows-per-wave-drafter-body-gemv` — Two weight rows per wave in a small-batch drafter-body GEMV, dispatched per quant format (P3, gemm-gemv; `techniques/gemm-gemv/two-rows-per-wave-drafter-body-gemv.md`)
- [ ] `nvfp4-qat-matched-kv-cache` — NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT (P3, kv-cache; `techniques/kv-cache/nvfp4-qat-matched-kv-cache.md`)
- [ ] `prompt-boundary-checkpoints-exact-retry` — Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse (P3, kv-cache; `techniques/kv-cache/prompt-boundary-checkpoints-exact-retry.md`)
- [ ] `protected-lru-prefix-cache-segment` — Protected LRU segment for prefix-cache retention (P3, kv-cache; `techniques/kv-cache/protected-lru-prefix-cache-segment.md`)
- [ ] `radix-tree-partial-prefix-eviction` — Partial tail eviction of long cached prefixes in the radix tree (P3, kv-cache; `techniques/kv-cache/radix-tree-partial-prefix-eviction.md`)
- [ ] `cooperative-single-launch-draft-steps` — Single cooperative launch for all draft steps with atomic cross-SM argmax (P3, launch-fusion; `techniques/launch-fusion/cooperative-single-launch-draft-steps.md`)
- [ ] `deferred-rmsnorm-into-consumer-gemm` — Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style) (P3, launch-fusion; `techniques/launch-fusion/deferred-rmsnorm-into-consumer-gemm.md`)
- [ ] `fused-deltanet-gdp-conv-recurrence-norm-megakernel` — Layer-wise fused DeltaNet/GDP conv1d, decay/beta, recurrence, and gated RMSNorm megakernel (P3, linear-attention-ssm; `techniques/linear-attention-ssm/fused-deltanet-gdp-conv-recurrence-norm-megakernel.md`)
- [ ] `gdn-decode-one-token-nontemporal-state` — One-token GDN decode step with the store in the update loop, then non-temporal state traffic (P3, linear-attention-ssm; `techniques/linear-attention-ssm/gdn-decode-one-token-nontemporal-state.md`)
- [ ] `gdn-decode-transposed-zero-barrier` — Zero-smem, zero-barrier GDN decode with transposed state and streaming stores (P3, linear-attention-ssm; `techniques/linear-attention-ssm/gdn-decode-transposed-zero-barrier.md`)
- [ ] `gdn-decode-value-column-split` — Value-column split of a head across blocks in GDN decode (P3, linear-attention-ssm; `techniques/linear-attention-ssm/gdn-decode-value-column-split.md`)
- [ ] `host-precomputed-magic-division` — Host-precomputed magic multiplier for device integer division (P3, low-level-gpu; `techniques/low-level-gpu/host-precomputed-magic-division.md`)
- [ ] `instruction-cache-hot-code-budget` — Instruction-cache budget: dead, cold and run-once code slows tuned kernels (P3, low-level-gpu; `techniques/low-level-gpu/instruction-cache-hot-code-budget.md`)
- [ ] `opaque-pins-and-warp-uniform-indices` — SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices (P3, low-level-gpu; `techniques/low-level-gpu/opaque-pins-and-warp-uniform-indices.md`)
- [ ] `sector-aware-shared-memory-staging` — Sector-aware shared-memory staging in storage order (P3, low-level-gpu; `techniques/low-level-gpu/sector-aware-shared-memory-staging.md`)
- [ ] `spread-fused-step-and-loads-before-stores` — Spread an issue-bound fused step across blocks and issue all loads before stores (P3, low-level-gpu; `techniques/low-level-gpu/spread-fused-step-and-loads-before-stores.md`)
- [ ] `draft-model-compatibility-audit` — Draft-model availability search and tokenizer compatibility audit (P3, methodology; `techniques/methodology/draft-model-compatibility-audit.md`)
- [ ] `higher-bpw-vs-faster-lowbpw-matched-comparison` — Matched comparison: higher-bpw quant beats faster low-bpw quant for agent quality (P3, methodology; `techniques/methodology/higher-bpw-vs-faster-lowbpw-matched-comparison.md`)
- [ ] `noise-injection-error-probes` — Noise/error injection probes for KL resolution and error character (P3, methodology; `techniques/methodology/noise-injection-error-probes.md`)
- [ ] `reasoning-length-overthinking-metric` — Reasoning length (overthinking) as a quant quality metric (P3, methodology; `techniques/methodology/reasoning-length-overthinking-metric.md`)
- [ ] `server-side-eval-endpoints` — Server-side KL eval, metrics and short-read endpoints (P3, methodology; `techniques/methodology/server-side-eval-endpoints.md`)
- [ ] `task-eval-vs-hosted-paired-significance` — Tiered task evals against the hosted model with paired significance (P3, methodology; `techniques/methodology/task-eval-vs-hosted-paired-significance.md`)
- [ ] `teacher-mass-masked-kl-buckets` — Separate KL on high-teacher-mass positions (mask chat-template prompt tokens) (P3, methodology; `techniques/methodology/teacher-mass-masked-kl-buckets.md`)
- [ ] `approximate-late-layer-state-long-prompts` — KVA: approximate late-layer state for long cold prompts (P3, model-specific; `techniques/model-specific/approximate-late-layer-state-long-prompts.md`)
- [ ] `cuda-graph-streaming-audio-codec` — Streaming audio codec as Triton kernels replayed from CUDA graphs (P3, model-specific; `techniques/model-specific/cuda-graph-streaming-audio-codec.md`)
- [ ] `duplex-speech-resumable-engine-request` — Full-duplex speech as one resumable engine request growing one position per frame (P3, model-specific; `techniques/model-specific/duplex-speech-resumable-engine-request.md`)
- [ ] `live-streaming-asr-decoding` — Live streaming ASR decoding: cache-aware RNN-T vs throttled re-decode vs rolling Whisper windows (P3, model-specific; `techniques/model-specific/live-streaming-asr-decoding.md`)
- [ ] `persistent-pinned-engram-gather-threads` — Persistent pinned gather threads with atomic row claiming and layer-ordered readiness (P3, model-specific; `techniques/model-specific/persistent-pinned-engram-gather-threads.md`)
- [ ] `runtime-control-vector-steering` — Runtime activation steering: control vectors and neuron directions applied to the residual stream (P3, model-specific; `techniques/model-specific/runtime-control-vector-steering.md`)
- [ ] `deepgemm-masked-grouped-gemm-topk-slots` — Masked grouped-GEMM scheduler with per-(token, top-k) output slots (P3, moe; `techniques/moe/deepgemm-masked-grouped-gemm-topk-slots.md`)
- [ ] `distance-decaying-asymmetric-draft-moe-safehighk` — Distance-decaying asymmetric draft MoE routing (SafeHighK) with free anchor-expert union reuse (P3, moe; `techniques/moe/distance-decaying-asymmetric-draft-moe-safehighk.md`)
- [ ] `shortcut-moe-mixer-concurrency-metal` — Shortcut Latent MoE and mixer concurrency inside MTLDispatchTypeConcurrent (P3, moe; `techniques/moe/shortcut-moe-mixer-concurrency-metal.md`)
- [ ] `stream-k-weight-streaming-moe` — Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges (P3, moe; `techniques/moe/stream-k-weight-streaming-moe.md`)
- [ ] `verify-consensus-singleton-tail-pruning` — Verify-consensus singleton-tail MoE expert pruning (Swift routing) (P3, moe; `techniques/moe/verify-consensus-singleton-tail-pruning.md`)
- [ ] `verify-pass-expert-gemv-tuning` — Multi-position expert GEMV prologue and occupancy tuning (P3, moe; `techniques/moe/verify-pass-expert-gemv-tuning.md`)
- [ ] `compressed-activation-exchange-over-pcie` — Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining) (P3, multi-gpu; `techniques/multi-gpu/compressed-activation-exchange-over-pcie.md`)
- [ ] `hybrid-dual-resident-pp2-prefill-tp2-decode` — Hybrid dual-resident micro-batched PP=2 prefill with seamless TP=2 decode (P3, multi-gpu; `techniques/multi-gpu/hybrid-dual-resident-pp2-prefill-tp2-decode.md`)
- [ ] `lock-free-cross-gpu-handoff-mapped-host-wait-value` — Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32) (P3, multi-gpu; `techniques/multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md`)
- [ ] `output-head-row-split-under-tp` — Output head split by vocabulary rows under tensor parallelism (2.36x, not 3x, and the exactness gate) (P3, multi-gpu; `techniques/multi-gpu/output-head-row-split-under-tp.md`)
- [ ] `pipeline-parallel-layer-split` — Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks) (P3, multi-gpu; `techniques/multi-gpu/pipeline-parallel-layer-split.md`)
- [ ] `sharded-lm-head-post-copy-scheduler-fence` — Vocab-sharded multi-GPU lm_head with narrow post-copy scheduler fence and pitched D2H (P3, multi-gpu; `techniques/multi-gpu/sharded-lm-head-post-copy-scheduler-fence.md`)
- [ ] `vocab-sharded-sampling-across-gpus` — Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather) (P3, multi-gpu; `techniques/multi-gpu/vocab-sharded-sampling-across-gpus.md`)
- [ ] `coarse-block-int8-activation-quant` — Int8 decode activations with one scale per 256 values (P3, numerics; `techniques/numerics/coarse-block-int8-activation-quant.md`)
- [ ] `emulate-reference-precision-without-native-format` — Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format (P3, numerics; `techniques/numerics/emulate-reference-precision-without-native-format.md`)
- [ ] `fast-math-intrinsics-activations` — Fast-math intrinsics for sigmoid, SiLU and normalizers (and when to avoid them) (P3, numerics; `techniques/numerics/fast-math-intrinsics-activations.md`)
- [ ] `fast-rope-sincos-range-reduction` — Fast RoPE sin/cos: Cody-Waite reduction and avoiding Payne-Hanek local memory (P3, numerics; `techniques/numerics/fast-rope-sincos-range-reduction.md`)
- [ ] `lazy-online-softmax-rescaling` — Lazy online-softmax rescaling with a stale max (P3, numerics; `techniques/numerics/lazy-online-softmax-rescaling.md`)
- [ ] `phase-aliased-vram-lending` — Lend decode-only weights' VRAM to prefill buffers (P3, offload-memory; `techniques/offload-memory/phase-aliased-vram-lending.md`)
- [ ] `pinned-staging-for-per-token-h2d-inputs` — Pinned staging buffers for per-token host-to-device inputs (P3, offload-memory; `techniques/offload-memory/pinned-staging-for-per-token-h2d-inputs.md`)
- [ ] `vision-tower-in-host-ram-or-cpu` — Vision tower kept in host RAM, loaded lazily or run on CPU (P3, offload-memory; `techniques/offload-memory/vision-tower-in-host-ram-or-cpu.md`)
- [ ] `prefill-tail-balanced-chunk-split` — Tail-balanced prefill chunk plan (equal chunks, runt rule, knee clause) (P3, prefill-batching; `techniques/prefill-batching/prefill-tail-balanced-chunk-split.md`)
- [ ] `dense-4bit-fp16-scale-per-16` — 4-bit dense weights with an fp16 scale per 16 (vmoe layout) (P3, quant-weights; `techniques/quant-weights/dense-4bit-fp16-scale-per-16.md`)
- [ ] `fp8-block-scaled-projection-exact-order-gemv` — FP8 block-scaled projection weights with an order-preserving GEMV (P3, quant-weights; `techniques/quant-weights/fp8-block-scaled-projection-exact-order-gemv.md`)
- [ ] `ggml-iq-codebook-expert-kernels` — ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels (P3, quant-weights; `techniques/quant-weights/ggml-iq-codebook-expert-kernels.md`)
- [ ] `hadamard-128-expert-rotation` — 128-block Hadamard rotation of routed experts with online activation rotation (P3, quant-weights; `techniques/quant-weights/hadamard-128-expert-rotation.md`)
- [ ] `lossless-6bit-nvfp4-block-scales` — Lossless 6-bit NVFP4 block scales (SC6) (P3, quant-weights; `techniques/quant-weights/lossless-6bit-nvfp4-block-scales.md`)
- [ ] `qad-fractional-q4-g256-w4a8-unpack` — Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums (P3, quant-weights; `techniques/quant-weights/qad-fractional-q4-g256-w4a8-unpack.md`)
- [ ] `selective-bf16-shadow-copies` — Selective BF16 shadow copies of quantized weights for large batches (P3, quant-weights; `techniques/quant-weights/selective-bf16-shadow-copies.md`)
- [ ] `host-sampler-candidate-truncation` — Host sampler candidate truncation (partial selection, logits within 30 T-scaled units of max, one copy per step) (P3, sampling; `techniques/sampling/host-sampler-candidate-truncation.md`)
- [ ] `sort-free-small-k-topk-multiblock-softmax` — Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax (P3, sampling; `techniques/sampling/sort-free-small-k-topk-multiblock-softmax.md`)
- [ ] `bounded-staging-weight-loader-low-ram` — Stream checkpoint weights through a bounded staging window on low-RAM hosts (Run:ai streamer in vLLM) (P3, serving-system; `techniques/serving-system/bounded-staging-weight-loader-low-ram.md`)
- [ ] `chat-prompt-token-cache` — Per-piece token-id LRU cache for chat prompt encoding (P3, serving-system; `techniques/serving-system/chat-prompt-token-cache.md`)
- [ ] `dense-weight-edit-overlay-gguf` — Weight-edit overlay GGUF carrying only changed dense tensors (P3, serving-system; `techniques/serving-system/dense-weight-edit-overlay-gguf.md`)
- [ ] `direct-io-parallel-pread-pinned-staging-loader` — O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap) (P3, serving-system; `techniques/serving-system/direct-io-parallel-pread-pinned-staging-loader.md`)
- [ ] `kv-state-forking-parallel-lanes` — Multi-hole infill and parallel lanes by forking KV and recurrent state (DankAttn /v1/infill, /v1/parallel) (P3, serving-system; `techniques/serving-system/kv-state-forking-parallel-lanes.md`)
- [ ] `tokenizer-build-concurrent-with-load` — Build tokenizer and grammar tables concurrently with weight loading (P3, serving-system; `techniques/serving-system/tokenizer-build-concurrent-with-load.md`)
- [ ] `burst-edit-predicted-outputs` — BurstEdit: predicted-output burst drafting for edits (P3, speculative; `techniques/speculative/burst-edit-predicted-outputs.md`)
- [ ] `constant-b-adaptive-two-branch-tree-recurrent-replay` — Constant-B adaptive 2-branch speculative tree with NoPE and SMEM recurrent-state replay (P3, speculative; `techniques/speculative/constant-b-adaptive-two-branch-tree-recurrent-replay.md`)
- [ ] `cross-request-suffix-decoding` — SuffixDecoding: cross-request suffix tree of prior outputs (P3, speculative; `techniques/speculative/cross-request-suffix-decoding.md`)
- [ ] `cuda-graph-draft-loop` — CUDA-graph the draft model / MTP draft loop (P3, speculative; `techniques/speculative/cuda-graph-draft-loop.md`)
- [ ] `in-graph-verify-truncation-moe-masking` — Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking (P3, speculative; `techniques/speculative/in-graph-verify-truncation-moe-masking.md`)
- [ ] `metal-single-cb-gpu-chained-mtp` — Single-command-buffer fused ReplaySSM commit, MTP KV ingest, and GPU-chained drafting with online-softmax confidence on Metal (P3, speculative; `techniques/speculative/metal-single-cb-gpu-chained-mtp.md`)
- [ ] `mixed-verify-prefill-step` — Mixed step: speculative verify rows and prefill chunks in one forward (P3, speculative; `techniques/speculative/mixed-verify-prefill-step.md`)
- [ ] `overlapped-side-stream-dflash-context-commit` — Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph (P3, speculative; `techniques/speculative/overlapped-side-stream-dflash-context-commit.md`)
- [ ] `reanchor-drafts-from-rejected-rows` — ReAnchor extra draft blocks from rejected verify rows (P3, speculative; `techniques/speculative/reanchor-drafts-from-rejected-rows.md`)
- [ ] `retrained-mtp-head-override` — Override the native MTP head with retrained multi-step-rollout weights (P3, speculative; `techniques/speculative/retrained-mtp-head-override.md`)
- [ ] `verify-window-by-batch-size` — Verify block width chosen by running batch size (P3, speculative; `techniques/speculative/verify-window-by-batch-size.md`)
- [ ] `vectorized-long-block-accept-kernel` — Vectorized prefix-reduction accept/bonus kernel for wide verify blocks (P3, speculative; `techniques/speculative/vectorized-long-block-accept-kernel.md`)
- [ ] `wide-m32-cuda-graphed-suffix-burst-edit-ze` — Confidence-gated wide M=32 CUDA-graphed SuffixDrafter verify under exact ZE / MZE (P3, speculative; `techniques/speculative/wide-m32-cuda-graphed-suffix-burst-edit-ze.md`)
- [ ] `zero-entropy-speculation-tree-verify` — Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice (P3, speculative; `techniques/speculative/zero-entropy-speculation-tree-verify.md`)
- [ ] `zero-extra-row-in-row-branch-verify` — Zero-extra-row in-row branch verification with a Triton expected-gain gate (P3, speculative; `techniques/speculative/zero-extra-row-in-row-branch-verify.md`)
