---
status: current
owns: Triage of the 894 techniques in ~/inference-optimization against hipEngine, ranked revisit candidates with implementation pointers, and framework-level generalization opportunities.
---
# Inference-optimization corpus triage

Status: 2026-12-20. This is a triage record, not a performance claim and not an implementation. The reviewed corpus is `~/inference-optimization` at commit `ef09124cd4a1c9f4bf6a29b13a62296385dd7497` (894 technique files in 20 categories); comparison is against hipEngine `main` at `3c0063ff4`. Numbers quoted from the corpus are external source measurements unless the row says hipEngine measured them; none were reproduced on a hipEngine host for this triage. Treat them as leads to test under `docs/OPTIMIZATION.md` and the quality gate in `docs/EXECUTION-PROFILES.md`.

The complete machine-readable record of all 894 rows is `INFERENCE-OPTIMIZATION-TRIAGE.json` beside this document. It carries every row's `id`, `name`, `category`, `disposition`, `priority`, `confidence`, `applies_to`, `reason`, `hipengine_pointers`, `revisit_note`, and `source_file`. This document reproduces the full details for all 155 candidates and an index of every technique in Appendix A.

## 1. Method and dispositions

- Every technique in `~/inference-optimization/techniques/` was assigned to one of 20 categories and reviewed against hipEngine source, docs, and `benchmarks/EXPERIMENTS.md`.
- Each row was checked for coverage against the corpus inventory; all 894 IDs appear once, and all cited corpus source files and hipEngine pointer paths resolve.
- Dispositions: `implemented` (mechanism already present, with hipEngine pointer), `candidate` (not present or incomplete; ranked P1-P3 with a revisit plan), `rejected` (source or hipEngine negative evidence; do not repeat unchanged), `not-applicable` (needs hardware/runtime/feature hipEngine does not have), `reference` (useful methodology or context, no direct change).
- Priorities: `P1` highest leverage or correctness value; `P2` strong follow-up; `P3` narrower, exploratory, or conditional. Confidence is the reviewer's confidence in the disposition, not a speedup estimate.
- This triage changed no engine code. Source numbers are not hipEngine measurements; use the repository's normal operator and model-quality gates before promoting any candidate.

## 2. Summary

| Disposition | Count |
| --- | ---: |
| implemented | 224 |
| candidate | 155 |
| not-applicable | 338 |
| rejected | 25 |
| reference | 152 |
| **total** | **894** |

Candidate priorities:

| Priority | Count |
| --- | ---: |
| P1 | 4 |
| P2 | 56 |
| P3 | 95 |
| **total candidates** | **155** |

### 2.1 Category counts

| Category | Reviewed | Implemented | Candidate | P1 | P2 | P3 | Not applicable | Rejected | Reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `attention-kernels` | 65 | 22 | 10 | 1 | 2 | 7 | 26 | 0 | 7 |
| `cpu-kernels` | 16 | 0 | 0 | 0 | 0 | 0 | 13 | 0 | 3 |
| `gemm-gemv` | 69 | 27 | 15 | 1 | 6 | 8 | 18 | 3 | 6 |
| `hardware-os` | 22 | 2 | 1 | 0 | 1 | 0 | 13 | 1 | 5 |
| `kv-cache` | 31 | 8 | 6 | 0 | 2 | 4 | 6 | 4 | 7 |
| `launch-fusion` | 38 | 16 | 3 | 0 | 1 | 2 | 13 | 5 | 1 |
| `linear-attention-ssm` | 23 | 12 | 6 | 0 | 2 | 4 | 4 | 1 | 0 |
| `low-level-gpu` | 77 | 19 | 11 | 1 | 5 | 5 | 40 | 2 | 5 |
| `methodology` | 115 | 16 | 14 | 0 | 7 | 7 | 17 | 0 | 68 |
| `model-specific` | 25 | 8 | 8 | 0 | 2 | 6 | 5 | 2 | 2 |
| `moe` | 68 | 20 | 8 | 0 | 2 | 6 | 36 | 0 | 4 |
| `multi-gpu` | 49 | 0 | 9 | 0 | 2 | 7 | 26 | 0 | 14 |
| `numerics` | 22 | 4 | 8 | 0 | 3 | 5 | 5 | 0 | 5 |
| `offload-memory` | 30 | 8 | 5 | 0 | 2 | 3 | 11 | 0 | 6 |
| `prefill-batching` | 25 | 11 | 4 | 0 | 3 | 1 | 7 | 2 | 1 |
| `quant-calibration` | 33 | 3 | 0 | 0 | 0 | 0 | 23 | 0 | 7 |
| `quant-weights` | 56 | 13 | 9 | 0 | 2 | 7 | 28 | 0 | 6 |
| `sampling` | 15 | 6 | 5 | 0 | 3 | 2 | 3 | 0 | 1 |
| `serving-system` | 74 | 18 | 9 | 1 | 2 | 6 | 43 | 0 | 4 |
| `speculative` | 41 | 11 | 24 | 0 | 9 | 15 | 1 | 5 | 0 |

### 2.2 Category findings

#### `attention-kernels` (65 techniques)

hipEngine already implements the portable core of most attention techniques: split-KV flash decoding and multi-query verify, GQA-packed decode/verify and WMMA prefill, query-in-registers MMA fragments, fused output-gate split-merge epilogues, conditional rescale skip, INT8 KV direct attention with BF16 Q, device radix top-k selection, and tensor-core sparse prefill attention for Qwen4Exp QSA. Hopper/Blackwell-specific mechanisms (wgmma, tcgen05/TMEM, TMA, clusters/DSMEM, PDL, FP8 tensor cores) do not apply to gfx11 and are marked not-applicable; several negative results are retained as reference. The main remaining opportunities are tensor-core indexer scoring (the highest-value Qwen4Exp long-context candidate), INT8 QK/PV GQA decode attention, longest-causal-first CTA scheduling for WMMA prefill, and smaller exact micro-optimizations (register-resident verify-window indexer scorer, interior-tile mask elision, batched split-merge loads, draft-step indexer reuse, stream-K batch partition, prologue load hoisting).

Top IDs: `sparse-indexer-tensor-core-scoring`, `int8-gqa-decode-attention`, `two-token-per-cta-longest-tiles-first-prefill-gqa`, `indexer-block-scorer-queries-in-registers`, `int8-qk-sageattention-prefill`, `interior-tile-mask-elision`, `one-round-parallel-split-merge`, `sparse-indexer-reuse-across-draft-steps`, `stream-k-flat-key-partition`, `attention-prologue-load-hoisting`.

#### `cpu-kernels` (16 techniques)

All 16 cpu-kernels techniques target CPU-resident expert offload, CPU expert host tuning, or CPU vector ISA dispatch for expert GEMVs; hipEngine is a GPU-only production engine with CPU reference kernels for correctness and a few host ThreadPoolExecutor paths (router/quant planning), not a CPU expert runtime. Accordingly no cpu-kernels entry is a candidate: the expert-kernel, executor, thread-pool, shared-lane, host-hardware and VNNI/AVX2/AVX-512 techniques are not-applicable to the current production path, while the uop-counting methodology, affinity-mask layout and spinning-thread placement are recorded as reference guidance. Generalization flag: these mechanisms are not model-specific — the expert kernels generalize across GGUF/MoE model families and the host scheduling/ISA-dispatch/affinity techniques apply framework-wide to any future CPU expert runtime — but they are inherently host/ISA-specific (AVX2/VNNI/AVX-512, P-core/E-core, pinned spinning pools) and only become relevant if hipEngine adds a CPU expert offload tier; current hipEngine host pools are ThreadPoolExecutor and already derive affinity in hy4_weights.py. No CPU expert code path, thread pool, or layout exists in hipEngine to modify today, so none should enter the implementation campaign unless CPU offload is separately planned.

#### `gemm-gemv` (69 techniques)

hipEngine already covers much of the gfx11 GEMM/GEMV surface: row-count/shape dispatch, multi-row weight reuse, T16/qmicro/pack8/Hy4 layouts, integer dp4a/iu8 WMMA and T16 WMMA prefill, dense BF16 rowtile GEMV, exact FP32 router paths, graph replay/buckets, and dequant+rocBLAS prefill; most NVIDIA sm_90/sm_120/Metal/MI50/CDNA-specific mechanisms (TMA, clusters/DSMEM, wgmma, cp.async/ldmatrix, block-scaled FP8, exact sm_90 GEMV, swap-AB n8) are not applicable to gfx11. The highest-value gap is library tuning: hipEngine uses hipBLASLt heuristics or fixed solution indices, while the source has large gfx1100/gfx1151 prompt gains from per-shape offline override tables; exhaustive offline search and rocBLAS solution tables follow. Portable kernel candidates are explicit next-K software prefetch/wide block fetches, per-arch split-K sizing (and an in-GEMM last-CTA combine), int8 WMMA 2-8 token verify across GGUF formats, hi/lo BF16 router prefill, small-N BF16 WMMA, interleaved q8_1 small-batch tables, drafter rows-per-wave tuning, stream-K for mid-M prefill tails, library pad-M/pretransposed-layout experiments, and lossless 12-bit BF16 decode with in-register exception correction. Generalization flag: several mechanisms are currently used or proposed for only one route/model family but generalize framework-wide — hipBLASLt/rocBLAS tuning, pad-M and pretransposed layout apply to every library-backed projection (Yue2, Laguna, Hy4, vision, GGUF F16); prefetch, split-K sizing/combine, small-batch verify and stream-K apply across GGUF/PARO/BF16 model families via registry/serving dispatch; router hi/lo applies to all FP32/BF16 MoE router families; the lossless codec applies to any BF16 dense model. Inherently model- or format-specific entries (EXL3/Hadamard, FRAC_Q4_G256 W4A8, Metal4/NAX, sm_52/sm_90 exact GEMV, MI50 drafter, LoRA) are flagged individually and should not be promoted beyond their formats.

Top IDs: `hipblaslt-tuning-override-table`, `cublaslt-offline-algorithm-search`, `software-prefetch-next-k-step`, `decode-gemv-split-k-sizing`, `int8-mma-small-batch-verify-gemm`, `exact-fp32-router-bf16-hi-lo-split`, `small-n-bf16-mma-gemv`, `in-gemm-last-cta-split-k-reduce`, `stream-k-and-tile-stealing`, `interleaved-small-batch-mmvq-per-arch-tables`, `two-rows-per-wave-drafter-body-gemv`, `pad-m-to-dodge-cublas-cliff`, `pretransposed-nn-weight-layout-cublas`, `lossless-12bit-coded-bf16-gemv`, `coded-weight-exception-correction`.

#### `hardware-os` (22 techniques)

Most hardware-os entries are host/OS/hardware-specific to NVIDIA, Apple or Intel setups and do not apply to hipEngine’s Linux ROCm gfx1100/gfx1151 targets; clock/power tuning is explicitly not a retained lever in hipEngine’s guide. Per-arch native build/cache identity is already implemented in hipengine/core/build.py and kernels/backends.py, and mapped-weight readahead advice is implemented only for the Qwen4Exp sparse PLE owner. The one actionable runtime candidate is rocm-host-memory-reclaim-and-queue-pitfalls: gfx1151 unified-memory/host-mapped paths match its KFD-userptr/cgroup/queue-priming hazards, and hipEngine currently sets queue/scratch defaults but not the paged-userptr reclaim env vars or priming workaround. The MI50 platform-state and ROCm-side-stream entries are measurement/correctness references; mi50-platform-state identifies a real provenance gap (AMD SMI clock/power/DPM state not uniformly captured). Generalization flags: readahead advice is currently Qwen4Exp-only and should be generalized to a shared mapped-weight loader; the ROCm host-memory candidate and side-stream correctness rule are framework/runtime-wide across models, not model-specific.

Top IDs: `rocm-host-memory-reclaim-and-queue-pitfalls`.

#### `kv-cache` (31 techniques)

Most KV-cache mechanisms are already present in hipEngine or are deliberately rejected/deferred. hipEngine implements refcounted paged KV with KVLiveSpans, token-id radix/prefix reuse, hybrid GDN+attention periodic state checkpoints, speculative-state checkpoints, per-token/head INT8 KV with direct split-K attention, and SWA ring sizing. Low-bit Hadamard/KIVI/KVarN/HIGGS-style codecs and SGLang-specific host-pool bugs do not apply or were rejected/deferred on quality/complexity evidence. The main remaining gaps are serving-level prefix-cache features: image-aware prefix keys, host parking for multi-session lineages, prompt-boundary root/exact-retry checkpoints, protected LRU retention, partial-tail radix eviction, and an opt-in NVFP4 long-context KV mode.

Top IDs: `expanded-image-prefix-cache-keys`, `multi-session-prefix-cache-host-parking`, `prompt-boundary-checkpoints-exact-retry`, `protected-lru-prefix-cache-segment`, `radix-tree-partial-prefix-eviction`, `nvfp4-qat-matched-kv-cache`.

#### `launch-fusion` (38 techniques)

Of 38 techniques, most are already implemented or inapplicable to gfx11. Graph replay/lifetime/shape-keyed capture, fused projections/activations/attention prep, and selected-expert MoE megakernels are present; PDL/TMA/cluster/DSMEM and whole-layer persistent megakernels have no gfx11 analogue or lost in hipEngine's own measurements. The main candidate is fusing the remaining gated-attention split (Qwen4Exp QSA gate_context / Muse Glimmer prep), plus two exploratory items (single-launch DSpark draft walk, deferred RMSNorm). Persistent megakernel and side-stream/prefetch experiments are rejected; routing and glue fusions are covered by cooperative router and combine+norm kernels.

Top IDs: `fused-gated-attention-call`, `cooperative-single-launch-draft-steps`, `deferred-rmsnorm-into-consumer-gemm`.

#### `linear-attention-ssm` (23 techniques)

Of 23 linear-attention/SSM techniques, 12 are already implemented: indexed GDN/conv state-index validation, fused conv+SiLU, register-resident row-split decode with hoisted decay/beta and fused norm/gate, gfx11-analogue decode layout, key-head-grouped/peer prefill, two-pass prepare+scan, token-walk recurrent prefill, FP16-state/FP32-math options, snapshot rollback with pointer-table commits, and explicit cu_seqlens varlen lookup. Chunked WY tensor-core prefill is rejected by hipEngine's own GD-4/GPF-8 evidence (FP32 WY kernel slower, WY8 failed the KL gate); four techniques are not applicable because they need CUDA cp.async/mbarrier, Blackwell tcgen05/TMEM, a mixed prompt+decode step, or a WY scan. The six candidates split into two framework-level mechanisms — in-kernel prefix-cache state snapshots for hybrid GDN/conv caches (P2) and ReplaySSM verify rollback with FP32 records and batched replay (P2) — plus three gfx11 GDN-decode kernel opportunities (transposed zero-barrier verify layout, c1-only value-column split, non-temporal state traffic; all P3) and a partial-fusion megakernel (P3). The P2 mechanisms generalize across Qwen3.5/Qwen4Exp/Qwen35 GDN families; the P3 decode variants are model-family-specific to GDN decode/verify.

Top IDs: `gdn-in-kernel-prefix-snapshot`, `replay-ssm-verify-rollback`, `fused-deltanet-gdp-conv-recurrence-norm-megakernel`, `gdn-decode-one-token-nontemporal-state`, `gdn-decode-transposed-zero-barrier`, `gdn-decode-value-column-split`.

#### `low-level-gpu` (77 techniques)

The low-level-gpu corpus is dominated by NVIDIA-specific ISA/compiler mechanisms (TMA, wgmma, clusters, PDL, SASS editing, sm_52/sm_120 tricks) that are not applicable to gfx1100/gfx1151, plus portable scheduling and correctness rules. hipEngine already implements many of the portable rules: DPP/permlane reductions, LDS bank-conflict padding/swizzles, vector-width loads, __launch_bounds__ occupancy tuning, manual unrolling, shared-memory reduction barrier discipline, partial-buffer reductions, software grid barriers, and non-temporal cache policy (currently Laguna-centric). The strongest remaining fit is the full-vocabulary sampler/argmax scan: sampling/sampler.hip still uses one-load-per-iteration strided loops that match unrolled-strided-vocab-loops-batched-loads, a framework-wide win across all models. Other plausible candidates are cross-block ordering/atomic cleanups (release-atomic-instead-of-threadfence, relaxed-poll-single-acquire, atomics-off-lockstep-path), branch-free load scheduling, and WMMA tail-trip specialization; each is per-kernel measured because the source projects show mixed/negative results and gfx11 differs from H200/MI325X. Generalization flags: 32-bit offsets are currently Hy4-checked-Q8_0-specific; load-cache-path qualifiers are concentrated in Laguna long-context owners; shared-memory trailing-barrier discipline is enforced by a Qwen4Exp/experiment case rather than a whole-codebase audit; sampler/vocab and WMMA-template candidates are inherently framework-wide, not model-specific.

Top IDs: `unrolled-strided-vocab-loops-batched-loads`, `branch-free-loads-before-branches`, `release-atomic-instead-of-threadfence`, `relaxed-poll-single-acquire`, `template-trip-count-instead-of-predicated-mma`, `atomics-off-lockstep-path`, `opaque-pins-and-warp-uniform-indices`, `sector-aware-shared-memory-staging`, `instruction-cache-hot-code-budget`, `host-precomputed-magic-division`, `spread-fused-step-and-loads-before-stores`.

#### `methodology` (115 techniques)

Methodology entries are mostly measurement/process guidance that hipEngine already follows through its execution profiles, operator and model-quality gates, provenance/benchmark rules and DUODISCOVER loop (68 reference, 16 implemented), while 17 are contest/NVIDIA/multi-GPU/vLLM-specific and not applicable to the current single-GPU ROCm targets. The strongest remaining gaps are practical quality/serving gates: early-EOT/usable-length damage detection, config-driven GDN gate activation, statistical soak estimates for tolerance bounds, A/A-calibrated placement-aware keep rules, per-GPU regression baselines, and cross-publisher quant normalization. Longer-context and reasoning-model quality diagnostics (position-bucketed KL, teacher-mass-masked KL, noise-injection resolution probes, reasoning-length metrics, paired task significance, server-side eval) are lower-confidence P3 extensions that need calibration before promotion. Generalization flag: several mechanisms are currently present only in one model/family (Qwen4Exp rate regression and long-context gates, Qwen3.5 primitive A/A smokes, per-family GDN kernels, Qwen/DFlash tokenizer fixtures, model-specific teacher-forced gates), but the gaps above are framework-wide: the candidates should be built as shared loader/registry, benchmark-harness, serving-gate and quality-evaluation capabilities that all model families inherit, not as new one-model scripts. The one inherently model-family-specific candidate is the GDN gate-activation rule (all GDN/linear-attention checkpoints), though its loader/registry parameterization is shared.

Top IDs: `early-eot-output-gate`, `gdn-output-gate-type-from-checkpoint`, `correctness-soak-failure-rate`, `aa-calibrated-keep-rule`, `perf-regression-check-per-gpu-baselines`, `cross-publisher-eval-scale-normalization`, `position-bucketed-long-context-kl`, `noise-injection-error-probes`, `teacher-mass-masked-kl-buckets`, `reasoning-length-overthinking-metric`, `task-eval-vs-hosted-paired-significance`, `server-side-eval-endpoints`, `draft-model-compatibility-audit`, `higher-bpw-vs-faster-lowbpw-matched-comparison`.

#### `model-specific` (25 techniques)

Of 25 model-specific techniques, 8 are implemented: fused hyper-connection kernels, redundant-work elimination in GR, native vision tower with MRoPE, off-GPU PLE/Engram row gather with overlap, quantized n-gram table codecs, GPU PLE gate/dilated conv, QSA sparse attention, and GGUF GDN convention mapping. Two are rejected (learned prefill compression at KL 0.050-0.095, looped recurrent depth at ~25% decode cost for no reliable gain) and five are not applicable because they are Haru/SDR/dual-3090-specific or DeepSeek-V4.1 Sinkhorn features absent from hipEngine. The strongest candidates are P2 engram prefill chunk-start helper-thread prefetch (generalizes to Hy4 Engram and Qwen4 PLE off-GPU tables) and P2 small-M WMMA hyper-connection kernels for verify rows 2-8 (generalizes to Qwen4Exp/Qwen3.8 HC/GR families). The six P3 candidates are exploratory or low-confidence: approximate late-layer state prefill (quality-risk, Qwen4Exp/Flash-Next-specific), HIP-graph replay of streaming VibeVoice codec frames, a generic resumable growing request for streaming speech (framework-level, Haru unsupported), live streaming ASR decoding, persistent pinned Engram gather threads (source parked at +0.49%), and runtime control-vector steering (source destabilized tool use). Two entries are reference guidance (block-scaled FP8 dequant pitfall, weight-delta SVD overlay-vs-full-quant analysis).

Top IDs: `engram-prefill-chunk-dedup-and-prefetch`, `low-rank-hyper-connection-tensor-core-kernels`, `approximate-late-layer-state-long-prompts`, `cuda-graph-streaming-audio-codec`, `duplex-speech-resumable-engine-request`, `live-streaming-asr-decoding`, `persistent-pinned-engram-gather-threads`, `runtime-control-vector-steering`.

#### `moe` (68 techniques)

Most MoE mechanisms in this category are already covered in hipEngine: device-side route grouping/tile maps, unique-expert dedup, fused router+top-k, fused combine/tail, size-dispatched selected/grouped paths, graph-safe MoE capture, DP4A/int8 experts, and selected/fused T=1 FFN megakernels. The strongest remaining opportunities are grouped-prefill scheduling/tile selection (heaviest-first persistent work queue, per-expert macro tile widths, persistent masked scheduler, stream-K) and quality-gated verify-pass routing/economics (singleton-tail or distance-decaying draft-expert pruning, verify-pass occupancy/prologue tuning). Multi-GPU EP/placement, CPU/SSD expert offload, Hopper TMA/wgmma/FP8 monokernels, and atomic/nondeterministic combine mechanisms do not apply to hipEngine's single-device gfx11 targets or conflict with its fixed-order deterministic reductions. Generalization flags: the grouped-prefill and verify-pass candidates are framework/registry-level mechanisms that apply across hipEngine's MoE families (Qwen3, Qwen4Exp, NemoChonk, Gemma4, Hy4, Inkling) and are not model-specific; shortcut_moe_mixer_concurrency is inherently model-specific to the shortcut_moe_pos1 architecture (currently only NemoChonk/Mistral 5), while the other non-candidates are hardware- or offload-specific and do not generalize.

Top IDs: `heaviest-first-atomic-moe-work-queue`, `per-expert-token-tile-selection`, `deepgemm-masked-grouped-gemm-topk-slots`, `verify-consensus-singleton-tail-pruning`, `distance-decaying-asymmetric-draft-moe-safehighk`, `verify-pass-expert-gemv-tuning`, `stream-k-weight-streaming-moe`, `shortcut-moe-mixer-concurrency-metal`.

#### `multi-gpu` (49 techniques)

hipEngine currently has no multi-GPU runtime: hipengine/distributed is empty, the server advertises world_size=1 and no tensor parallel, and docs/reference/TENSOR_PARALLEL.md plus the QWEN38-27B-GFX1100-TP2 campaign are design gates only. Most of this category is therefore not applicable today: 8x H200 NVLink/NVLS/EP/SP/DP techniques, CUDA Green Contexts/cuBLAS/legacy IPC specifics, and large multi-GPU MoE layouts require hardware or runtimes hipEngine does not have. The relevant subset clusters around the planned dense TP2 path on a W7900 + 7900 XTX PCIe pair: the TP2 cost model, NCCL-free mapped-host all-reduce, host-mapped flag handoff, compressed activation exchange, output-head/vocab sampling sharding, and a PP2-prefill/TP2-decode hybrid for the PCIe prefill bottleneck. A second cluster is methodology that hipEngine's design gate already anticipates: PCIe topology/peer-access measurement, cross-device event/copy ordering, rank-divergence lockstep tests, per-device rocBLAS handles, and symmetric/epoch-flag barrier patterns. All candidates are future work pending the TP2 Packet 0 break-even measurement; none should affect the single-GPU default path.

Top IDs: `tensor-parallel-tp2-over-pcie`, `nccl-free-allreduce-via-mapped-host-memory`, `compressed-activation-exchange-over-pcie`, `lock-free-cross-gpu-handoff-mapped-host-wait-value`, `hybrid-dual-resident-pp2-prefill-tp2-decode`, `output-head-row-split-under-tp`, `vocab-sharded-sampling-across-gpus`, `pipeline-parallel-layer-split`, `sharded-lm-head-post-copy-scheduler-fence`.

#### `numerics` (22 techniques)

The applicable numerics work is concentrated in scalar math on hot paths and attention softmax/indexer arithmetic: folding sm_scale*log2e into base-2 attention scores, replacing libm/FP64 softplus/GDN transcendentals with stable FP32 fast forms, and a gfx11 two-pass error-bound sparse-attention block scorer with exact top-k rescore. Targeted fast-math epilogues, fast RoPE sincos reduction, FP8/bf16 reference-rounding emulation, coarse 256-wide int8 activation scales, and lazy online-softmax rescaling are narrower or profile-dependent P3 candidates. hipEngine already implements fixed-order deterministic reductions, FP32 precision-sensitive intermediates (GDN state, QSA indexer, attention scores/softmax), explicit FMA/rounding boundaries, and rowtile/wave sweeps; those need no new work. Generalization flags: all seven proposed numerics mechanisms are framework/attention/quantization-layer mechanisms that apply across multiple hipEngine models and backends, not single-model features; only which models require FP8-reference emulation is model-specific. FP8 hardware techniques (OCP/FNUZ, FP8 PV MMA, tensor-core softmax denominators), low-precision accumulator folding, and constant-scale-before-RMSNorm are inapplicable on gfx11/hipEngine's current model paths, while MUFU offload, packed f16x2 exponentials and reduced-precision partials are negative reference evidence.

Top IDs: `fold-softmax-scale-log2e-into-scores`, `avoid-slow-libm-and-fp64-in-hot-kernels`, `tf32-error-bound-rescore-topk`, `fast-math-intrinsics-activations`, `fast-rope-sincos-range-reduction`, `emulate-reference-precision-without-native-format`, `coarse-block-int8-activation-quant`, `lazy-online-softmax-rescaling`.

#### `offload-memory` (30 techniques)

hipEngine is a resident-weight, torch-free HIP engine, so most offload-memory techniques for host-RAM/NVMe expert tiers, CPU expert lanes, huge pinned expert arenas, and CUDA/Metal batch-copy APIs do not apply. The mechanisms that do apply are already present in specific places: lazy mmap PLE tables and Hy4 Engram SSD row reads, page-cache drop-behind controls, mapped host token embeddings, elastic VMM KV growth, pinned PLE/activation staging, and persistent scratch/arena reuse. The strongest remaining opportunities are operational around those file-backed tables and multimodal towers: background PLE page-cache warming, streaming vision weights from host RAM, deferring/lazy vision materialization, and auditing remaining pageable per-step H2D uploads; phase-aliased VRAM lending is a lower-priority small-VRAM option. The category also supplies useful cost-model warnings (DRAM contention, host-tier round-trip cost, stager thread profiles, VRAM budgeting) if an expert offload tier is ever added.

Top IDs: `background-page-cache-prewarm-mmapped-tables`, `vision-tower-host-streaming`, `vision-tower-in-host-ram-or-cpu`, `pinned-staging-for-per-token-h2d-inputs`, `phase-aliased-vram-lending`.

#### `prefill-batching` (25 techniques)

Of 25 prefill-batching techniques, 11 are already implemented in hipEngine: token-budget continuous batching rounds, chunk-size admission ladder, layer-outer packed prefill, KVLiveSpans varied-length decode, aliased prefill scratch planning, configurable prefill/decode cadence, final-row output head, conservative prompt+max_tokens admission, bounded queue/batch window, dense sub-batch chunk processing, and batched slot-slab decode; the async-overlap-scheduler guidance is a reference because hipEngine already has no async scheduler. Two are rejected by source evidence (admission delayer, two-stream prefill micro-batches) and seven are not applicable because they need host-RAM/NVMe expert tiers, layer-split copy lanes, CPU expert compute, gfx906 rocBLAS solution tables, multi-GPU stream multiplexing, or DeepSeek-V4.1 sliding-window late layers. The four candidates are framework/serving-level rather than model-specific: flat-token-budget batching that merges due decode rows into the prefill forward (P2, generalizes to all runners), unread last-layer post-attention skip for non-consumed prefill rows (P2, generalizes to all prefill), cohort-aware shared-prefix prefilling with KV/state cloning (P2, generalizes to all prefix-cache models), and a tail-balanced equal-chunk planner (P3, narrower and hardware-sensitive). The unread-last-layer and flat-token-budget candidates interact with the linear-attention GDN mixed-step split and should be revisited together.

Top IDs: `flat-token-budget-continuous-batching`, `shared-prefix-dedup-in-prefill-cohort`, `unread-last-layer-skip-breakable-cuda-graph`, `prefill-tail-balanced-chunk-split`.

#### `quant-calibration` (33 techniques)

Most techniques in this category are offline quantizer calibration, Hessian/GPTQ, bit-allocation or quantizer-tooling methods; hipEngine is an inference runtime with no quantizer stack, so those are not-applicable or reference methodology. hipEngine's production GGUF recipes already reflect sensitivity-tiered mixed precision and down/back-half protection: Q8_0 dense and head/embedding, Q4_K gate/up experts, Q5_K/Q6_K down experts, and F32 small tensors in UD-Q4_K_XL, and the loader accepts arbitrary mixed per-tensor GGUF recipes. MTP draft vocabulary and hot-vocab row selection are implemented runtime features; the identity-Hessian MTP quantization recipe itself is offline. No calibration candidate is proposed. The model-quality gate uses committed gold and retrieval corpora with SHA-256 manifests, not a quantizer calibration corpus.

#### `quant-weights` (56 techniques)

hipEngine already implements most portable quant mechanisms: GGUF Q4/Q5/Q6/Q8, IQ3_XXS/IQ4_XS/IQ2_XS, NVFP4 decode and WMMA, T16/qmicro, planar/tile-major layouts, and Q8_0 hyper-connection/dense/head weights in UD-Q4_K_XL. NVIDIA wgmma/Blackwell FP4, Metal, CDNA-specific, hybrid CPU-MoE and offline quantizer/format families are not applicable. The byte-permute magic-number decode is implemented for T16/NVFP4; the IQ4 register-immediate variant was measured and dropped on gfx1151. Remaining candidates are format and bandwidth experiments: weight-only FP8 GEMV, a lossless 12-bit BF16 codec, missing IQ codebook types, QAD W4A8 unpack, Hadamard expert rotation, dense 4-bit, BF16 shadow copies, NVFP4 scale packing, and FP8 block-scaled projections.

Top IDs: `fp8-weight-only-pow2-row-scales-amd`, `lossless-12bit-bf16-weight-codec`, `ggml-iq-codebook-expert-kernels`, `qad-fractional-q4-g256-w4a8-unpack`, `hadamard-128-expert-rotation`, `dense-4bit-fp16-scale-per-16`, `selective-bf16-shadow-copies`, `lossless-6bit-nvfp4-block-scales`, `fp8-block-scaled-projection-exact-order-gemv`.

#### `sampling` (15 techniques)

Native GPU sampling is the default for supported PARO and GGUF rows, with counter-based SplitMix64 RNG, bounded top_k<=64, full-vocab sorted top-p/min-p, and zero full-vocabulary D2H. hipEngine already implements lowest-id argmax ties, exact speculative rejection sampling, sampled-MTP exact verification, temperature-matched Gemma4 drafting, and exact NemoChonk LM-head screening. Remaining gaps are performance and serving mechanisms: radix-select thresholds for full-vocab sampling, sparse penalties/logit_bias processing, GPU-applied llguidance grammar masks, multi-block small-k top-k, and host-fallback partial selection. Approximate Q2 head screening, Gumbel-only temperature sampling, and hesitation-token penalties are not adopted.

Top IDs: `radix-select-topk-topp-threshold`, `sparse-penalties-logit-bias-single-pass`, `structured-output-grammar-masks-llguidance`, `sort-free-small-k-topk-multiblock-softmax`, `host-sampler-candidate-truncation`.

#### `serving-system` (74 techniques)

Of 74 techniques, most are cloud fleet/hydration/agent-harness operations that do not map to a single-model local engine. hipEngine already covers server readiness/usage accounting, prefix caching, tool streaming, clean engine shutdown, GGUF native decoding, build cache, KV budget, and quantized serving. The main gap is segment-aware chat-template tokenization to prevent control-token injection in message content; other candidates are load-time repack speed/sidecar caching, startup readiness smoke placement, long-chat token cache, low-RAM/parallel pread loading, overlay GGUF, parallel KV/state lanes, and concurrent tokenizer build.

Top IDs: `segment-aware-chat-template-tokenization`, `fast-load-time-weight-repack`, `fast-readiness-signaling`, `chat-prompt-token-cache`, `dense-weight-edit-overlay-gguf`, `bounded-staging-weight-loader-low-ram`, `direct-io-parallel-pread-pinned-staging-loader`, `kv-state-forking-parallel-lanes`, `tokenizer-build-concurrent-with-load`.

#### `speculative` (41 techniques)

Of the 41 speculative techniques, 11 are implemented in hipEngine, 5 rejected, 1 not applicable, and 24 are candidates (9 P2, 15 P3). hipEngine already covers MTP/NextN chained self-speculation across Qwen4Exp, Qwen3.x GGUF/PARO, NemoChonk and Gemma 4; DFlash/DFlash2 block drafting with the top-16 Markov selector on Qwen4-35B-A3B, Muse Glimmer 1.5 and Laguna; Inkling 2 Mini DSpark; request-local prompt lookup/n-gram and its Qwen4Exp MTP hybrid; PLE conv rewind by recompute; exact verify arithmetic for Gemma 4 assistant MTP; request-local truncated draft vocab; multi-token decode verify kernels; and adaptive on/off/depth governors (NemoChonk AR fallback, adaptive depth/budget). The strongest gaps are framework- and kernel-level rather than model-specific: fused draft-head argmax/top-k (avoids full draft logit write/read), bounding or sharing DFlash draft KV with the target sliding-window pool, choosing verify width at kernel tile stairs, filling the weight-bound flat region with verify rows under concurrency, and a profiled per-step draft-length cost model; these generalize across MTP/DFlash providers and to the registry/planner/serving layer. On-device single-graph speculative step and deferred host accept sync target the eager host-loop providers (Muse Glimmer DFlash, Qwen4Exp MTP) and generalize to the shared native-cycle ABI. Tree verification (token-tree/DDTree, ZE tree, two-branch recurrent replay, in-row branch) and agentic-edit suffix drafting (suffix automaton shadow views, cross-request suffix, BurstEdit, M=32 wide verify) are mostly model/task-specific or depend on wide verify >8, and should start from the existing tree compiler/PromptLookup seams; DFlash2 tree/ZE and wide verify are inherently tied to the DFlash2 lattice and block geometry. Negative evidence is consistent across source and hipEngine: confidence-based early stopping, per-type draft caps, heavier drafters, MTP-head own-output distillation, and speculative verify riders in cold prefill chunks all lost, and pipelined multi-GPU row staging does not apply to hipEngine's single-GPU resident execution.

Top IDs: `verify-rows-in-weight-bound-regime`, `verify-block-length-at-tile-stairs`, `fused-sharded-draft-head-topk`, `draft-kv-in-target-swa-slots`, `cost-model-per-step-draft-length`, `on-device-single-graph-spec-accept`, `greedy-accept-sync-elimination`, `token-tree-verification`, `suffix-automaton-shadow-view-drafting`, `verify-window-by-batch-size`, `cuda-graph-draft-loop`, `in-graph-verify-truncation-moe-masking`, `retrained-mtp-head-override`, `zero-entropy-speculation-tree-verify`, `mixed-verify-prefill-step`.

## 3. Single-model mechanisms worth generalizing

# Single-model mechanisms worth generalizing

The corpus repeatedly shows a mechanism landing in one engine or model and then
transferring to others. hipEngine already has several high-value mechanisms
scoped to one model/family, one quant, or one backend. These are framework
opportunities, not just model-specific follow-ups: implement the generic
capability once, keep a capability-gated selector and an unfused/exact
fallback, and let other models inherit it where their shapes and quality gates
admit it. Do not gate on model identity; gate on geometry, quant, dtype,
backend, and live-span/layout capabilities.

| Mechanism today | Where it lives now | Generic form | Models / backends that should inherit | First step and gate |
| --- | --- | --- | --- | --- |
| Exact Q8-screened LM-head argmax (screen all vocab rows, rescore survivors exactly) | NemoChonk only: `hipengine/runtime/nemochonk_device.py` (`lm_head_screen_*`), `hipengine/kernels/hip_gfx1151/nemochonk.hip`; documented in `docs/model-cards/MODEL-NEMOCHONK.md` | Quant-axis head plugin: build a coarse screen representation at load, run a cheap bounded screen for argmax/top-k, rescore survivors with the exact full-precision order, and fall back to the ordinary head | All vocab heads and backends: BF16/F16/F32, Q8_0, Q6_K, Q5_K, Q4_K; Qwen3.x/3.8/4, Gemma4, Muse, Laguna, Inkling, Hy4, NemoChonk; AR decode and MTP/verify | Factor screen pack/argmax out of NemoChonk into the linear/sampling registry; add generic Q8_0/Q6_K screens; prove operator exactness for rows 1-16 and large vocabularies; measure on Qwen3.8-27B, Qwen4, NemoChonk. Corpus: `screened-lm-head-exact-argmax`. |
| Full-vocab sampling, penalty/grammar processors, and argmax scans | Native GPU sampler covers supported PARO/GGUF rows; some models or JSON/tool-constrained rows fall back to host. Full-vocab scans use strided one-load loops, dense penalty passes, bitonic sorts, and host grammar masks | Generic sampler/processor plugin: exact radix/partial selection, batched full-vocab loads preserving tie/accumulation order, sparse CSR penalties/logit-bias/suppression, GPU-applied grammar masks, and exact host fallback | All models and both backends; structured-output serving; AR and speculative verify | Port the four-load strided scan first (`unrolled-strided-vocab-loops-batched-loads`, P1); then radix-select thresholds, sparse processors, and llguidance mask upload; gate exact lower-id ties, RNG sequence, and full-vocab parity. Corpus sampling and low-level-gpu categories. |
| Hybrid prefix cache with recurrent/conv state snapshots, COW pages and retained anchors | Implemented in Qwen35 (`hipengine/generation/qwen35_gguf.py`, `hipengine/runtime/qwen35_gguf_prefix_state.py`), Qwen4Exp (`qwen4_exp_prefix_cache.py`, `qwen4_exp_serving_prefix.py`), NemoChonk (`nemochonk_device.py`), Muse (`muse_glimmer_context.py`); not uniform across all hybrid families | Shared prefix-cache layer: radix/page cache for KV plus copy-on-write recurrent/conv state snapshots keyed by prompt boundary, with capacity/byte accounting, image-aware content keys, host parking, protected LRU segments, partial-tail eviction, and serving admission | All hybrid/GDN families: Qwen3.5/3.8/4, Qwen4-35B, Ornith, EVIE, Surya, NemoChonk GDP, Flash-Next; any backend with `KVLiveSpans`; multimodal prefix keys for vision models | Inventory which generators expose prefix reuse and which only match full-attention KV; define one state-snapshot interface over `KVLiveSpans`; add in-kernel snapshot writes and image content keys; test bit-exact vs cold prefill and rollback; corpus `hybrid-prefix-cache-periodic-state-anchors`, `prompt-boundary-checkpoints-exact-retry`, `longest-common-token-prefix-reuse`, `expanded-image-prefix-cache-keys`, `multi-session-prefix-cache-host-parking`, `protected-lru-prefix-cache-segment`, `radix-tree-partial-prefix-eviction`. |
| Whole-step/request-owned decode graphs and PM4 transport | Per-family graph sessions: `qwen4_exp_step_replay.py`, `gemma4_decode_graph.py`, `gguf_decode_graph.py`, `gguf_packed_decode_graph.py`, `moe_graph.py`, `qwen35_gguf_graph_lifetime.py`, `hipengine/core/pm4/*` | Shared graph cache/lifetime/transport layer; kernels keep graph-safe contracts (device-side position/params, no private scratch or a declared scratch slot, branch/capacity keys); combined draft+verify+accept+KV-inject speculative graphs | All decode models on gfx1100/gfx1151 (and CUDA where supported), AR and MTP/verify; models that still replay segmented graphs or run eagerly should inherit | Audit kernels for capture constraints and host-side token/position copies; factor graph lifetime and PM4 branch keys out of per-family code; extend the native-cycle graph to eager Muse/Qwen4Exp speculative loops; compare graph vs eager per model because graph capture is not universal (NemoChonk rejected it as GPU-busy, Muse needs scratch-free attention); corpus `graph-capturable-device-side-params`, `side-stream-graph-branches`, `whole-block-persistent-layer-kernels`, `on-device-single-graph-spec-accept`. |
| Multi-row weight reuse and small-M tensor-core paths | Per-model implementations: Hy4 pairrows/superblock/dense panels (`hy4_expert_i8`, `hy4_expert_super`), Qwen4Exp coltile/rowbatch (`gguf_k_gemv`), NemoChonk W8 rowtile4/8/16 (`w8a16_linear`), Ornith pack8; gaps remain in router, shared expert, GDN/QSA indexer, GR/HC, PLE and dense Q8 roles | Registry capability: row-tile and tensor-core variants keyed by `(backend, quant, shape, rows)` selected by capability and shape, with the one-row/exact owner as fallback; include hi/lo BF16 router GEMM, small-N BF16 WMMA, int8 WMMA verify, explicit next-K prefetch, and wave-targeted split-K with deterministic combine | All models/backends for M=2..16 verify and prefill; especially models whose router/shared/GDN/GR roles still use one-row kernels; gfx1151 40-CU underfill | Audit every projection role for multi-row coverage; add generic row-tile variants to shared GGUF linear/MoE plugins; prototype hi/lo router and int8 verify on one format; A/B on Qwen3.8, Qwen4, Muse, Gemma4, NemoChonk; corpus `multi-token-gemv-weight-reuse`, `batch-invariant-gemv-kernel`, `rowsplit-gemm-small-batch`, `int8-mma-small-batch-verify-gemm`, `small-n-bf16-mma-gemv`, `exact-fp32-router-bf16-hi-lo-split`, `software-prefetch-next-k-step`, `decode-gemv-split-k-sizing`. |
| Library GEMM tuning and solution pinning | Ad hoc per route: fixed hipBLASLt index (e.g. Yue2 index 4), narrow rocBLAS solution tables (Hy4/GGUF Q6 F16); no framework-wide override table | Offline-tuned per-shape hipBLASLt/rocBLAS solution table keyed by `(arch, CU count, ROCm build, m, n, k)` with exhaustive accepted-solution enumeration, cold-L2 timing, and graph replay; load-time fallback to library heuristics | All library-backed projections on gfx1100/gfx1151: Yue2, Laguna F16, Hy4 value/vision, GGUF F16 prefill, dense F16/BF16, multimodal towers | Harvest real production shapes per model/graph bucket, tune offline with rotating cold-L2 buffers, bundle an override table, validate through `LLM.generate()`/`serve` and the quality gate; retune on ROCm upgrades; corpus `hipblaslt-tuning-override-table` (P1), `cublaslt-offline-algorithm-search`, `pad-m-to-dodge-cublas-cliff`, `pretransposed-nn-weight-layout-cublas`. |
| GDN prefill rowsplit/peer/WY chunking and speculative state rollback | Qwen4Exp GDN rowsplit/peer (`qwen4_exp_gdn.py`, `qwen4_exp_batch_gdn.py`); shared Qwen35 GDN; chunked WY has specific rejected rows in `benchmarks/EXPERIMENTS.md` and results artifacts; per-token state snapshots in verify | Geometry-qualified linear-attention prefill plugin (rowsplit, peer, chunked WY) with exact/fallback owners and per-geometry quality gates; ReplaySSM-style compact FP32 record-and-replay for accepted verify tokens | All GDN/linear-attention families: Qwen3.5/3.8/4, Qwen4-35B, Ornith, EVIE, Surya, Flash-Next, NemoChonk GDP if the recurrence matches | Read the rejected WY rows first; expose rowsplit/peer as capability-selected variants rather than Qwen4Exp-only code; port to another GDN geometry and gate operator + model quality; corpus `gdn-chunked-wy*`, `gdn-in-kernel-prefix-snapshot`, `replay-ssm-verify-rollback`. |
| Attention decode/verify/prefill kernels | Gemma4 flash decode (`gemma4_attention`), Muse shared decode (`muse_glimmer_decode_attention_shared`), Inkling split/chunked, Qwen4Exp QSA ordered three-pass, Surya split-K, GGUF flash prefill; each is model/geometry-specific | Shared attention plugin with a shape policy over `(head_dim, GQA, KV dtype, live spans, verify rows)`: flash key-slices, GQA-packed WMMA, split-KV combine, INT8 WMMA QK/PV decode, longest-causal-first prefill grid, interior-tile mask elision, base-2 softmax, ordered exact path for sparse/indexed attention | All attention families on gfx1100/gfx1151: Qwen3.x/3.8/4, Qwen4-35B, Gemma4, Muse, Laguna, Inkling, NemoChonk sparse MQA, Surya | Extract Gemma4 flash key-slice + combine into the shared attention layer; reverse causal prefill CTA order; add verify-row path sharing K/V loads; test long context, split-count policy and bit-exact single-row parity; corpus `split-kv-flash-decoding`, `split-kv-multi-query-verify-attention`, `gqa-packed-decode-attention`, `two-token-per-cta-longest-tiles-first-prefill-gqa`, `int8-gqa-decode-attention`, `fold-softmax-scale-log2e-into-scores`, `interior-tile-mask-elision`. |
| MoE grouped/int8/superblock/fused expert kernels | Hy4 int8 WMMA/superblock (`hy4_expert_i8`, `hy4_expert_super`), Qwen4Exp Q4/Q5/Q8 grouped/WMMA, Inkling NVFP4 selected WMMA/Q8 dot, NemoChonk MXFP4 grouped/sorted, Ornith pack8; all tied to one model/layout | Generic MoE expert plugin: route-tile planner, grouped/sorted expert WMMA/DP4A, fused gate/up+SiLU, shared-expert fusion, route-tail skip, heaviest-first persistent work queue, mixed macro-tile widths, capability-gated by quant/layout/backend | All MoE families and quants: Qwen3.x MoE, Qwen4, Gemma4, Muse, Laguna, Inkling, Ornith, Hy4, NemoChonk | Factor the route-tile planner and registry variants; benchmark the same generic kernel on Qwen3.5 MoE, Qwen4-35B, Gemma4, Muse, Laguna, NemoChonk; gate per geometry/quant with the production quality gate; corpus `dp4a-int8-expert-kernels`, `moe-grouped-gemm`, `fused-moe-gate-up-silu`, `heaviest-first-atomic-moe-work-queue`, `per-expert-token-tile-selection`. |
| Sparse attention / QSA / indexer | Qwen4Exp QSA (`qwen4_exp_qsa`): ordered three-pass decode, block-table scatter, radix top-k, wave32 sparse attention; NemoChonk sparse MQA/indexer in `nemochonk.hip` | Shared sparse-attention contract: tensor-core indexer scoring, block-table-aware key/index scatter, split-KV verify, query-in-registers scorer, bounded error-rescore, draft-step selection reuse, exact ordered fallback | Qwen4Exp/Qwen4, NemoChonk sparse MQA, any future sparse-attention model; both backends | Compare QSA and NemoChonk indexer/selection implementations; factor common scoring/top-k/scatter; prototype F16/BF16 WMMA indexer scoring with FP32 rescore; test 2K-64K and sparse-boundary transitions; corpus `indexer-block-scorer-queries-in-registers`, `qwen-sparse-attention-qsa`, `sparse-indexer-tensor-core-scoring` (P1), `sparse-indexer-reuse-across-draft-steps`, `tf32-error-bound-rescore-topk`. |
| Hyper-connections / gated residuals | Qwen4Exp GR/HC (`fused/qwen4_exp_gr.py`, `qwen4_exp_runner.py`), Qwen3.8, Hy4 `hy4_hc_gate`; NemoChonk wide residuals are a different architecture | Generic HC plugin: low-rank down/inject/up, grouped RMSNorm, Sinkhorn mixing, Q8 weight-only HC, combine+norm fusion, small-M tensor-core HC paths, token-count path selection | Qwen4/Qwen3.8/Hy4/DeepSeek-like HC families; gfx11 and CUDA | Generalize HC geometry/shape selection; fuse combine+norm; add small-M tensor-core HC; test M=1..8; corpus `low-rank-hyper-connection-tensor-core-kernels`, `hyper-connection-fusion`, `hyper-connection-q8-weight-only`. |
| Offload / tiered Engram-PLE-expert storage | Two separate off-GPU row-gather implementations: Hy4 file-backed Engram preads (`hipengine/loading/hy4_engram.py`, `hy4_weights.py`, `hy4_device.py`) and Qwen4Exp PLE mmap table + pinned staging ring (`qwen4_exp_materialize.py`, `qwen4_exp_runner.py`); no shared offload tier for other large tables/MoE and no chunk-start prefetch for either | Generic host-RAM/SSD table reader: mmap/pread, background page-cache prewarm, pinned staging, parallel direct I/O, row dedup and chunk-start prefetch, tiered expert cache with VRAM/RAM/disk budgets | Large MoE/PLE on 24-48 GB cards: Hy4, Qwen4 PLE, Flash-Next, future DeepSeek-style models; gfx1100/gfx1151 | Factor the two row-gather paths into a shared loading/offload module; add chunk-start helper prefetch, page-cache prewarm and pinned staging; measure gather wait/major faults and decode latency; corpus `ngram-embedding-table-off-gpu-async-row-gather`, `engram-prefill-chunk-dedup-and-prefetch`, `background-page-cache-prewarm-mmapped-tables`, `tiered-expert-placement-vram-ram-nvme`, `direct-io-parallel-pread-pinned-staging-loader`. |
| Vision encoder memory and execution | Per-family vision runners (Qwen4Exp, Gemma 4, Muse Glimmer, NemoChonk) keep vision weights device-resident and materialize them eagerly; no shared streaming or phase-aliased budget | Generic multimodal memory policy: lazy/deferred vision materialization, host-RAM weight streaming into a reusable device budget, shared vision preprocess/encode kernels keyed by geometry/backend, phase-aliased VRAM lending for text-only vs image turns | All multimodal models on 24-48 GB cards (Qwen4Exp vision, Gemma 4, Muse Glimmer, NemoChonk); gfx1100/gfx1151 | Inventory vision weight size and residency per model; implement lazy materialization and host streaming behind a capability key; measure text-only memory and image-encode latency; corpus `vision-tower-host-streaming`, `vision-tower-in-host-ram-or-cpu`, `phase-aliased-vram-lending`. |
| Quant codec / block decoders | Per-quant/per-model kernels across `hipengine/kernels/hip_gfx1100/quant/` and `hip_gfx1151/`; mixed-format coverage differs by model and backend | One block-format decoder abstraction per quant reused by dequant, GEMV, GEMM and embedding lookup; aligned load-time repack; IQ codebook kernels; Q8_1 activation packing; FP8 weight-only decode; lossless BF16 codecs | All GGUF formats and both backends; FP8 safetensors models; close Q5/Q6/Q8/IQ gaps and mixed-format expert banks | Audit format coverage per backend/model; unify decoder helpers and aligned repack; benchmark and quality-gate each format; corpus `gguf-native-block-decoders`, `tiled-gguf-mma-layout`, `mmq-int8-tensor-core-gguf-gemm`, `ggml-iq-codebook-expert-kernels`, `fp8-weight-only-pow2-row-scales-amd`, `lossless-12bit-bf16-weight-codec`. |
| Load-time repack and startup path | Host NumPy repack with per-out-tile loops in Qwen4Exp/Qwen35 loaders; eager startup runs chat smoke/scratch/MTP smoke before readiness; no overlay GGUF or bounded-staging loader | Shared loader path: batched/LUT/cached-permutation repack (host or GPU), optional sidecar cache, readiness after required warmup only, bounded pinned staging/parallel pread for low-RAM hosts, tensor-name overlay GGUF | All GGUF/safetensors models; gfx1100/gfx1151; large cold loads on 16-32 GB hosts | Profile repack/startup on one real tensor and full model; batch tiles or move to GPU without changing arithmetic; separate non-essential smoke from readiness; corpus `fast-load-time-weight-repack`, `fast-readiness-signaling`, `bounded-staging-weight-loader-low-ram`, `direct-io-parallel-pread-pinned-staging-loader`, `dense-weight-edit-overlay-gguf`. |
| GGUF GDN convention adapter | Qwen35 family loader handles folded `+1` norms, `A = -exp(A_log)` and tiled value-head order; other GDN loaders have separate paths; gate activation (SiLU vs sigmoid) hard-coded by family | Central load-time convention adapter for GGUF GDN families, shared by loaders and kernel views, reading and validating `output_gate_type` and recurrence metadata from the checkpoint | Qwen3.5/3.8/4, Ornith, EVIE, Surya and future GDN GGUFs | Audit every GDN loader for the three conventions plus gate type; share the adapter and add teacher-forced parity tests; corpus `undo-gguf-gdn-conventions-at-load`, `gdn-output-gate-type-from-checkpoint`. |
| Speculative infrastructure | Per-model MTP/DFlash2/DFlash/DSpark providers; shared consumer map exists in `docs/reference/SHARED-SPECULATIVE-OPTIMIZATION.md`; draft KV pools sized per model; draft heads write full logits | Shared draft/verify providers: fused draft-head argmax/top-k, draft KV in target SWA slots, verify width at tile stairs/weight-bound flat region, profiled draft-length cost model, single combined draft+verify+accept graph, deferred accept sync, exact rejection, tree verification, prompt lookup/suffix drafting | All speculative-capable models/backends: Qwen4Exp, Qwen4, Muse Glimmer, NemoChonk, Flash-Next, Laguna, Inkling | Inventory draft providers and draft KV sizing; factor shortlist/head/top-k and acceptance policy; test on Qwen4, Flash-Next, Muse, NemoChonk; corpus speculative category, especially `fused-sharded-draft-head-topk`, `draft-kv-in-target-swa-slots`, `verify-block-length-at-tile-stairs`, `verify-rows-in-weight-bound-regime`, `cost-model-per-step-draft-length`, `on-device-single-graph-spec-accept`, `token-tree-verification`. |
| Serving/prefill scheduler and cohort execution | Prefill and decode execute as separate forwards in the same continuous round; shared-prefix cohorts are not deduped before first completion; last-layer post-attention runs on unread prompt rows; host-parked multi-session prefix lineages absent | Shared scheduler plan: flat token-budget mixed prefill+decode forward, cohort shared-prefix prefilling with KV/state cloning, unread-last-layer skip on non-final prefill rows, longest-causal-first attention grids, host-parked multi-session lineages | All resident runners/backends; Qwen4Exp, Qwen35 GGUF, NemoChonk, dense models; agentic multi-session serving | Measure mixed-round weight-read duplication and last-layer tail cost; add flat-token-budget and unread-tail paths behind capability checks; test exact logits and prefix/state rollback; corpus `flat-token-budget-continuous-batching`, `shared-prefix-dedup-in-prefill-cohort`, `unread-last-layer-skip-breakable-cuda-graph`, `multi-session-prefix-cache-host-parking`. |
| Hot-path numerics | Some kernels call libm `log1pf`/`expf`/`powf`/`sinf`/`cosf` and FP64 in GDN/rotary/softmax; attention uses `expf` with per-score scaling; indexer uses FP32-only scoring | Framework numerics policy: stable FP32 fast approximations with hoisted per-head constants, base-2 softmax scaling, exact FP32 rescore for bounded tensor-core approximations, and no FP64 in hot paths | All models/backends; attention, GDN, router, RoPE, softplus/sigmoid hot paths | Audit hot kernels for FP64/libm calls and softmax base; replace with exactness/quality-gated approximations; measure end-to-end per model; corpus `avoid-slow-libm-and-fp64-in-hot-kernels`, `fold-softmax-scale-log2e-into-scores`, `tf32-error-bound-rescore-topk`. |
| Per-model chat, tool-call and grammar adapters | `hipengine/chat/*` and `server/tool_stream.py` are per-format (Qwen XML, Muse, Mistral v15, Poolside); Hy4 tool-call serving is not implemented; streaming deltas are XML-only or buffer-then-emit; templates rendered as one string | Generic tool-call streaming and segment-aware tokenization interface: model-owned renderer/parser, shared OpenAI/Anthropic delta emitter and UTF-8-safe detokenizer, grammar adapter by tokenizer | All chat/tool-capable models and HTTP endpoints | Factor the XML streamer behind a format interface; implement segment-aware tokenization first (`segment-aware-chat-template-tokenization`, P1); add Mistral v15/Muse/Gemma4 streaming parsers and literal control-token parity tests; corpus `incremental-tool-call-streaming`, `segment-aware-chat-template-tokenization`. |
| Methodology and quality gates | hipEngine already follows many patterns (`docs/EXECUTION-PROFILES.md`, `docs/OPTIMIZATION.md`, `docs/TESTING.md`); corpus adds cross-model patterns | Campaign-wide methodology: A/A-calibrated keep floors and placement randomization, failure-rate soak, per-GPU regression baselines, teacher-mass-masked and position-bucketed KL, early-EOT/usable-length gate, cross-publisher eval normalization | All campaigns/models/backends | Add the missing checks to the campaign template and apply to every kernel promotion; corpus methodology category. |

## 4. Revisit queue

All 155 candidates are below with their full description, implementation pointers, and revisit plan. Suggested first passes: the four P1 items are ordered here by a practical sequence, not by expected speedup: `segment-aware-chat-template-tokenization` (correctness/security, clear parity fixture), `unrolled-strided-vocab-loops-batched-loads` (framework-wide sampler/argmax scan), `hipblaslt-tuning-override-table` (library lever across all library-backed projections), and `sparse-indexer-tensor-core-scoring` (larger kernel/quality-gated long-context opportunity). Confirm each against current source before starting; pointers are leads, not an implementation.

### 4.1 P1 candidates

#### attention-kernels

#### `sparse-indexer-tensor-core-scoring` — Sparse-attention indexer scoring on tensor cores (P1, confidence: medium)

- **Applies to:** Qwen4Exp QSA indexer scoring at long context (prefill and decode); gfx11
- **Why / evidence:** Qwen4Exp QSA's lightning indexer scores every pooled/compressed key block against a few indexer heads, so its cost grows with context while sparse attention cost is capped; hipEngine currently scores blocks with FP32 scalar kernels (`qsa_score_f32` parent and tiled/rows FP32 kernels), not tensor cores. gfx11 has F16 WMMA and the entry shows FP16 MMA indexer scoring cuts DeepSeek V4.1 indexer time 5.7x and q4x pooled-key reads 16x by sharing each decoded key tile across heads/queries; this is a direct high-value fit to hipEngine's primary Qwen4Exp long-context target, subject to quality gates because block selection may change.
- **Revisit plan:** Build/screen an F16 WMMA indexer-score kernel for QSA (tile many query rows/heads against a key-block tile staged once in LDS, FP16 operands with FP32 accumulation, preserving ReLU-per-head sum and scale). First step: measure indexer score share at 4K-64K and compare block-selection agreement, teacher KL/top-1, and prefill/decode timing vs the exact FP32 score kernel; if selection differences fail quality, keep exact FP32 fallback or limit to opt-in. Gate model quality/retrieval and end-to-end prefill A/B; pitfalls: indexer top-k is exact/tie-ordered today, FP16 scores can flip near-threshold blocks, and WMMA tile packing must handle 4 index heads x 128 dims.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.py`; `hipengine/runtime/qwen4_exp_runner.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/sparse-indexer-tensor-core-scoring.md`

#### gemm-gemv

#### `hipblaslt-tuning-override-table` — hipBLASLt per-shape tuning override table for decode batch sizes (P1, confidence: high)

- **Applies to:** gfx1100/gfx1151 and all hipBLASLt-backed projections (Yue2, Laguna, Hy4, vision, GGUF F16, dense F16)
- **Why / evidence:** The source has gfx1100/gfx1151 tables with large prompt gains (RX 7900 XTX 1.7K/6.5K prompts 682->1,038 and 857->1,524 tok/s; Strix Halo 3.1-14.1x per GEMM, median 6.2x), while hipEngine uses heuristics or a fixed solution index and ROCM-AI records the offline tuner as unused. This is the highest-value library lever for gfx11.
- **Revisit plan:** Harvest real production (m,n,k) shapes from every hipBLASLt route on gfx1151/gfx1100 (Yue2 AR/NAR, Laguna F16, Hy4 value/vision, GGUF Q6 F16 prefill, dense F16), tune offline with rotating cold-L2 buffers per library build and arch/CU, bundle an override table, and validate through LLM.generate()/serve plus the quality gate; retune on ROCm upgrades and key by CU count. Currently hipBLASLt tuning is ad hoc per route (fixed index 4/Yue2, rocBLAS solutions for Hy4/GGUF): generalize framework-wide across all hipBLASLt-backed projections and model families, not model-specific, and consider rocBLAS solution tables where hipBLASLt has no kernels.
- **hipEngine pointers:** `docs/reference/ROCM-AI.md 70,85,223,535`; `hipengine/core/hipblaslt.py`; `scripts/hipblaslt_algo_scan.py`; `hipengine/runtime/laguna_f16_hipblaslt.py`; `hipengine/runtime/yue2_ar.py`; `docs/model-cards/MODEL-YUE2.md 543,642`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/hipblaslt-tuning-override-table.md`

#### low-level-gpu

#### `unrolled-strided-vocab-loops-batched-loads` — Hand-unroll strided vocabulary loops by 4 with batched loads in inline-PTX kernels (P1, confidence: high)

- **Applies to:** gfx1100/gfx1151 sampling/full-vocab argmax/top-k scans; all models
- **Why / evidence:** hipengine/kernels/hip_gfx1100/sampling/sampler.hip scans the full vocabulary with the exact strided loop pattern (for (int64_t i = tid; i < vocab_size; i += blockDim.x)) in its top-k/temperature and argmax/sum paths (around lines 131, 338, 382, 463 and 617), loading one value per iteration; this is the latency-bound pattern the technique fixed with four batched loads and an in-order body. The portable fix preserves argmax tie-breaking and accumulation order, and generalizes to every model’s full-vocab sampler/lm_head argmax rather than one family.
- **Revisit plan:** Start in sampling/sampler.hip (and argmax/sum loops in linear/lm_head.hip): hand-unroll the block-strided vocab loops by 4 (or vec8 where alignment allows), issuing four independent loads before running the body in original index order so tie-breaking/FP accumulation stays bit-exact. Measure on gfx1100 and gfx1151 at 32K-256K vocab with greedy and top-p, inspect ISA for load grouping and VGPR/scratch, and keep the original loop as fallback. Pitfall: the sequential cumulative scan in the top-p selection loop is order-dependent and should not be batched; only the parallel argmax/top-k/sum scans are candidates. This is framework-wide and model-independent.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/sampling/sampler.hip`; `hipengine/kernels/hip_gfx1100/linear/lm_head.hip`; `docs/RDNA3-TUNING-GUIDE.md §5.4`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/unrolled-strided-vocab-loops-batched-loads.md`

#### serving-system

#### `segment-aware-chat-template-tokenization` — Exact chat-template port with segment-aware tokenization (control-token anti-injection) (P1, confidence: high)

- **Applies to:** all chat models / server tokenization
- **Why / evidence:** hipEngine renders the chat template to one string and tokenizes it with added special tokens overlaid, so literal control-token text in user/tool content can tokenize as real control tokens; only Nemochonk's `encode_messages` explicitly avoids special-token splitting for message content. The source renders the template as segments, allows specials only in template segments, and shows 96 byte-identical template cases plus 3 intentional control-string differences while keeping prefix-cache exactness and preventing control-token injection.
- **Revisit plan:** Implement segment-aware chat tokenization for the server chat path: render template as template/user/tool segments, encode template segments with the full tokenizer and message content with an ordinary-text encoder (no added-special matching), and preserve exact token ids for normal inputs. Start with Qwen4Exp/Gemma4/Muse/Hy4 and a parity fixture including literal `<|im_end|>`/`<|im_start|>`/tool markers; keep raw `/tokenize` semantics unchanged. Pitfalls: per-model added-token lists, tool-call JSON segments, byte-level tokenizers, exact prefix-cache token sequence, and not breaking existing tokenizer parity tests.
- **hipEngine pointers:** `hipengine/tokenization/nemochonk.py`; `hipengine/tokenization/gguf.py`; `hipengine/chat/qwen4_exp.py`; `hipengine/server/api.py`; `tests/test_unit_qwen4_exp_qwen4_chat_template.py`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/segment-aware-chat-template-tokenization.md`

### 4.2 P2 candidates

#### attention-kernels

#### `int8-gqa-decode-attention` — INT8 QK and PV GQA decode attention (P2, confidence: medium)

- **Applies to:** INT8 KV decode attention on gfx11 (Qwen3.x/Qwen4 dense, INT8 KV path)
- **Why / evidence:** hipEngine has INT8 per-token/head KV and direct split-K attention that keeps Q in FP32 and dequantizes K/V inside the kernel, but it does not quantize Q, decoded K, softmax P and V to INT8 and run QK/PV on INT8 WMMA. gfx11 provides INT8 WMMA (`v_wmma_i8`), so the technique's tensor-core INT8 decode attention is portable; the entry reports large decode gains at 4K-64K for +0.23% PPL, which could speed hipEngine's long-context INT8 KV capacity path.
- **Revisit plan:** Prototype an INT8-WMMA GQA decode attention kernel for hipEngine's INT8 KV path (quantize Q and decoded K per row, softmax P per row, V with per-row scale; QK/PV on INT8 WMMA with int32 accumulators and FP32 rescale). First step: operator screen vs the current INT8-KV/BF16 reference on 4K-64K shapes for KL/top-1 and microbench; then integrate behind a registered variant with strict fallback. Pitfalls: per-row P quantization changes arithmetic/quality, gfx11 INT8 WMMA throughput may be bandwidth-limited at short context, and exact ordered reduction contracts must be preserved or quality-gated.
- **hipEngine pointers:** `docs/KERNELS.md`; `docs/reference/KVCACHE.md`; `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/int8-gqa-decode-attention.md`

#### `two-token-per-cta-longest-tiles-first-prefill-gqa` — 2-token-per-CTA GQA=16 prefill attention with longest-tiles-first CTA scheduling (P2, confidence: high)

- **Applies to:** causal GQA prefill attention on gfx11 (Qwen3.5 flash_prefill_wmma, QSA WMMA, Muse flash prefill)
- **Why / evidence:** hipEngine already implements the 2-token-per-CTA/GQA-packed half of this technique (flash_prefill_wmma packs two query tokens and all eight GQA heads into 16 WMMA rows; QSA/Muse pack queries/heads too), but its causal prefill grids launch query blocks in increasing order, so the longest causal prefixes are scheduled last and can create a wave tail on the final wave. Reversing the query-block CTA mapping to schedule longest tiles first is an exact scheduling change that the entry measured as a large prefill win (-25% M=512 on dual 3090).
- **Revisit plan:** Map query-block CTA indices in reverse order (longest causal prefix first) in flash_prefill_wmma and the QSA/Muse WMMA causal prefill kernels, keeping all per-block addressing/arithmetic identical. First step: paired prefill A/B on gfx1151 and gfx1100 at several prompt lengths (512-4096) with the same token IDs; gate bit-exact logits/quality and prefill latency. Pitfall: block-scheduler order is not strictly guaranteed, and very long prompts may already be bandwidth-bound; keep only on measured end-to-end prefill win.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/flash_prefill_wmma.hip`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa_wmma.hip`; `hipengine/kernels/hip_gfx1100/attention/muse_glimmer_flash_prefill.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/two-token-per-cta-longest-tiles-first-prefill-gqa.md`

#### gemm-gemv

#### `cublaslt-offline-algorithm-search` — Offline exhaustive cuBLASLt algorithm search and pinned per-shape plans (P2, confidence: high)

- **Applies to:** all hipBLASLt/rocBLAS-backed projections on gfx1100/gfx1151 and dense F16/BF16 models
- **Why / evidence:** Source shows offline enumeration/pinning removes split-K reduce/memset nodes at small M and that heuristics can be up to 1.63x off; hipEngine currently screens only zero-workspace heuristics and pins a fixed index (e.g. fast_algorithm index 4 for Yue2 AR/NAR) rather than exhaustive per-shape search. rocBLAS solution enumeration exists but is used only in narrow routes.
- **Revisit plan:** Extend HipblasLtProblem/hipblaslt_algo_scan to enumerate all accepted solutions (including workspace/split-K/reduction variants), harvest real production shapes per model/graph bucket on gfx1151/gfx1100, time cold-L2 with rotating weights and graph replay, and pin winners per library build; gate output parity within the arithmetic profile and prefer offline pinning over load-time timing. Currently only Yue2 AR/NAR and GGUF Q6 F16 use fast_algorithm/solution screens: generalize the mechanism framework-wide to every hipBLASLt/rocBLAS-backed projection (Yue2, Laguna, Hy4 value/vision, GGUF F16 prefill, dense F16) across model families, not model-specific.
- **hipEngine pointers:** `hipengine/core/hipblaslt.py`; `hipengine/core/rocblas.py`; `scripts/hipblaslt_algo_scan.py`; `docs/reference/ROCM-AI.md 70,85,223,535`; `docs/model-cards/MODEL-YUE2.md 543,642`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/cublaslt-offline-algorithm-search.md`

#### `decode-gemv-split-k-sizing` — Split-K factor sizing for decode GEMVs (per architecture, per launch wave count) (P2, confidence: high)

- **Applies to:** gfx1151 (40 CU) / gfx1100 (96 CU) small-N decode projections: GDN a/b, router, shared gate, QSA/drafter, selected expert down
- **Why / evidence:** Source shows split-K sizing must be per architecture/launch wave target and deterministic, and can fill underused SMs on narrow N; hipEngine sizes split-K for attention spans but dense/selected small-N GEMMs use one block per output/row tile and can underfill on 40-CU gfx1151. No global constant should be used.
- **Revisit plan:** Measure blocks/waves for production small-N decode projections on gfx1151/gfx1100 (GDN in_proj_a/b, router, shared gate, QSA/drafter projections, selected expert down); add deterministic per-split output slots with a per-arch wave target and even K chunks only where underfilled, never auto-select float atomics. Generalizes across model families via shape/CU dispatch, not model-specific; current split-K sizing is only in attention/span plans, so port the sizing helper to the GEMM registry/serving dispatch.
- **hipEngine pointers:** `docs/KERNELS.md 154,184,209,245-247,331`; `hipengine/kernels/hip_gfx1100/vibevoice/attention_spans_splitk.hip`; `docs/reference/ROOFLINE-gfx1151.md §7`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/decode-gemv-split-k-sizing.md`

#### `exact-fp32-router-bf16-hi-lo-split` — Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores (P2, confidence: high)

- **Applies to:** FP32/BF16 MoE router prefill on gfx1151/gfx1100 (Qwen3.x, Qwen4Exp, Qwen3.8 Flash-Next, Gemma4)
- **Why / evidence:** Source gives ~3e-6 relative error at tensor-core speed and qfnx cut Qwen3.8 Flash-Next router+shared-gate from 20% to 4% of an 8K prefill; hipEngine routers use exact F32 multirow/FFMA or an F16 WMMA owner, not hi/lo BF16. gfx11 BF16 WMMA has the same peak as F16, so the precision/speed trade is portable.
- **Revisit plan:** Profile router prefill share on gfx1151/gfx1100 for Qwen3.8 Flash-Next/Qwen4Exp/Qwen3.x and prototype a hi/lo BF16 WMMA router (split FP32 weights into hi/lo, or split FP32 activation when weights are BF16) against the current multirow F32/tile4 and F16 WMMA paths; gate near-tie top-k and logits vs an FP32 reference (not bit-exact, ~3e-6), and use fixed-order split-K reduction. Generalizes via a router registry variant across all FP32/BF16 MoE router families, not model-specific; current multirow F32 is Qwen4Exp-focused and f32_hidden_f16_wmma is gfx1151-aliased.
- **hipEngine pointers:** `docs/KERNELS.md 154,655-673,960-971`; `hipengine/kernels/hip_gfx1100/moe/router.hip`; `hipengine/kernels/hip_gfx1100/moe/router.py`; `docs/reference/ROOFLINE-gfx1151.md`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md`

#### `int8-mma-small-batch-verify-gemm` — INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches (P2, confidence: high)

- **Applies to:** gfx1151/gfx1100 2-8 token verify/short batches across GGUF Q4_K/Q5_K/Q6_K/Q8_0 and MoE/dense models
- **Why / evidence:** Source shows decoding each weight once into an int8 tile for 2-8 tokens cuts verify cost (dsx T=6 842->51 us, nbx v2 cut Q4_K loop instructions 2.1x and lifted Q4_K_M decode 91.4->138.1 tok/s); hipEngine has multi-row reuse but not a general int8 WMMA verify path across quant formats. On gfx11 INT8 WMMA has the same peak as FP16, so the gain must come from decode-once and instruction reduction, not a 4x rate.
- **Revisit plan:** Profile 2-8 token verify/short batches on gfx1151/gfx1100 (Qwen4Exp NextN/DFlash2, Qwen4 MTP, Muse Glimmer DFlash2, Laguna DFlash) and check weight reads/decode per token; prototype a piece-major int8 WMMA path with quantized-activation chunk sums and exact min/offset correction for one format (Q4_K or Q6_K), with strict fallback and quality gate. Do not assume a 4x INT8 rate: gfx11 INT8 WMMA equals FP16 peak, so the gain must come from decoding weights once and fewer instructions. Generalizes across GGUF formats and model families, not model-specific; current int8 WMMA is concentrated in Hy4 panels and Q4/Q5/Q8 selected prefill.
- **hipEngine pointers:** `docs/KERNELS.md 169,172,245-247,287,312,331,337-338`; `hipengine/kernels/hip_gfx1151/hy4_expert_i8.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_q8_1_selected_prefill.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_q5_k_q8_1_selected_prefill.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_mmq_prefill.hip`; `docs/reference/ROOFLINE-gfx1151.md §3.1,§6.4`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/int8-mma-small-batch-verify-gemm.md`

#### `small-n-bf16-mma-gemv` — Small-N BF16 tensor-core GEMVs (8-warp, coalesced, zero-atomic split-K) (P2, confidence: medium)

- **Applies to:** gfx1151/gfx1100 small BF16 projections at 2-8 verify tokens (router, shared gate, GDN a/b, QSA, drafter)
- **Why / evidence:** Source replaces scalar-FMA small BF16 GEMVs with tensor-core kernels that reuse weights across 2-8 tokens and use zero-atomic split-K, cutting aux/drafter projections by 30-50%; hipEngine has dense_gemv rowtile vector FMA and T16 WMMA for quantized weights but no small-N BF16 WMMA path. gfx11 WMMA is 16x16x16, so square-tile waste is larger than m16n8 at T<=4 and LDS staging can regress.
- **Revisit plan:** Profile small BF16 projections at verify widths 2-8 on gfx1151/gfx1100 (Qwen4Exp NextN/DFlash2, Qwen4 MTP, Muse Glimmer DFlash2, Laguna BF16 DFlash, Gemma4) and compare dense_gemv rowtile against a WMMA 16x16x16 small-N kernel with zero-atomic per-split output slots or shared reduction; account for square-tile waste (T<=4 may stay rowtile) and LDS staging cost. Generalizes across MoE/linear-attention/drafter model families via row-count/shape dispatch, not model-specific; current dense_gemv rowtile is generic but not tensor-core.
- **hipEngine pointers:** `docs/KERNELS.md 149,154,209,458`; `hipengine/kernels/hip_gfx1100/linear/dense_gemv.hip`; `hipengine/kernels/hip_gfx1100/linear/dense_gemv.py`; `docs/reference/DRAFTER_DENSE_ROOFLINE.md`; `docs/reference/ROOFLINE-gfx1151.md §6.4`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/small-n-bf16-mma-gemv.md`

#### `software-prefetch-next-k-step` — Software prefetch of the next K step's activations and quant blocks in quantized GEMM/GEMV (P2, confidence: high)

- **Applies to:** gfx1100/gfx1151 quantized decode/small-M across GGUF Q4_K/Q5_K/Q6_K/Q8_0/IQ and T16/qmicro
- **Why / evidence:** Source shows explicit one-step-ahead activation/raw-block loads and wide block fetches cut quantized decode/small-M 11-22% on sm120 while deeper prefetch loses registers; hipEngine has a two-stage K pipeline only in one exact coltile chain and most raw/pack8/Q4_K/Q5_K/Q6_K/IQ/T16 loops rely on compiler load placement. gfx11 compilers can similarly sink loads.
- **Revisit plan:** Disassemble hot K loops of production GGUF decode/small-M kernels (Q4_K/Q5_K/Q6_K/Q8_0/IQ, T16/qmicro) on gfx1151/gfx1100; add explicit one-step-ahead register double-buffering for activations and raw block/scale words (wide aligned loads) where missing, gate M>=8/16 (source regressed at M=8), and watch VGPR/scratch and occupancy; A/B the shipped build. Generalizes framework-wide across quant kernel bodies and model families, not model-specific; the existing two-stage pipeline covers only one exact coltile path.
- **hipEngine pointers:** `docs/KERNELS.md 245-247,289,319-321,331,336-338`; `hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip`; `docs/reference/ROOFLINE-gfx1151.md §6.4,§9.5`; `docs/RDNA3-TUNING-GUIDE.md`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/software-prefetch-next-k-step.md`

#### hardware-os

#### `rocm-host-memory-reclaim-and-queue-pitfalls` — ROCm host-memory and queue pitfalls for offload engines on consumer Radeons (P2, confidence: medium)

- **Applies to:** gfx1151 unified-memory / host-mapped weights and gfx1100 host-offload; framework/runtime-wide
- **Why / evidence:** The pitfalls target consumer Radeons under ROCm 7.x with host-mapped/unified weights, which matches hipEngine’s gfx1151 GTT/TTM model and mapped PLE/GGUF paths; hipEngine already sets queue/scratch defaults (hipengine/kernels/backends.py: GPU_MAX_HW_QUEUES=2 on gfx1151, HSA_SCRATCH_SINGLE_LIMIT=8 MiB on gfx1100) and documents GTT/TTM (RDNA3-TUNING-GUIDE.md §9.3), but does not handle the paged-userptr reclaim env vars or the two-queue priming workaround, and cgroup/desktop-VRAM effects are unaddressed.
- **Revisit plan:** Audit a gfx1151/gfx1100 long-running mapped-weight path (e.g., sparse PLE or GTT-resident model) for KFD userptr reclaim timeouts and cgroup MemoryHigh/page-cache interaction; test HSA_USERPTR_FOR_PAGED_MEM=0 / GPU_PINNED_MIN_XFER_SIZE and two-queue startup priming as explicit, reversible runtime env policies with bit-exact outputs and soak tests. Keep user env overrides winning and do not add model gates; this is framework/runtime-wide, not Qwen4Exp-specific. Pitfall: env vars must be set before libamdhip64 loads (hipengine/kernels/backends.py already has the pre-load hook), and some workarounds are ROCm-version-specific.
- **hipEngine pointers:** `hipengine/kernels/backends.py`; `docs/RDNA3-TUNING-GUIDE.md §7.3`; `docs/RDNA3-TUNING-GUIDE.md §9.3`; `docs/reference/DEBUG-GFX1151-STALL.md`; `docs/reference/ROCM-AI.md`; `hipengine/loading/qwen4_exp_materialize.py`
- **Corpus source:** `~/inference-optimization/techniques/hardware-os/rocm-host-memory-reclaim-and-queue-pitfalls.md`

#### kv-cache

#### `expanded-image-prefix-cache-keys` — Image-aware prefix caching with expanded visual spans (P2, confidence: high)

- **Applies to:** multimodal prefix caching (Muse Glimmer, NemoChonk, Qwen4Exp vision, Gemma4 vision); gfx1151/gfx1100 serving
- **Why / evidence:** hipEngine currently avoids the identical-placeholder-image cache bug by disabling or truncating prefix reuse at image spans: Muse Glimmer caps reusable_prefix at the first image position, and NemoChonk clears/does not save its prefix checkpoint when embedding overrides are present. That is safe but loses all reuse for repeated images and for text after an image. The technique makes image spans cacheable by keying them with a per-image content tag repeated across the visual token span and translating the hit back to a valid prompt boundary.
- **Revisit plan:** Add content-tag material to the prefix-cache key for visual spans: derive a stable digest from the projected image features (or image bytes/decoder output) per span, repeat that tag over the span's placeholder tokens, and translate a cache hit back to the prompt token boundary before resuming. First test: two identical images hit, two different images with identical placeholder IDs miss, and text after an image reuses the image span. Keep the existing truncate-at-first-image path as the conservative fallback and gate exactness/telemetry (cached tokens, restore bytes, image mismatch zero hits).
- **hipEngine pointers:** `hipengine/runtime/muse_glimmer.py`; `hipengine/generation/muse_glimmer_multimodal.py`; `hipengine/generation/nemochonk.py`; `hipengine/generation/gemma4_multimodal.py`; `hipengine/generation/qwen4_exp_serving_prefix.py`
- **Corpus source:** `~/inference-optimization/techniques/kv-cache/expanded-image-prefix-cache-keys.md`

#### `multi-session-prefix-cache-host-parking` — Multi-session prefix cache: park idle conversation lineages' KV/state in host RAM and restore on return (P2, confidence: medium)

- **Applies to:** agentic multi-session serving (Qwen4Exp, Qwen3.x/Qwen35 GGUF, NemoChonk); gfx1100/gfx1151
- **Why / evidence:** hipEngine keeps prefix checkpoints in device memory (Qwen4ExpPrefixCache has a 32 GiB-capped LRU device budget; Qwen35/NemoChonk checkpoints are device/session state), while only the NextN provider prefix checkpoint stores KV in owned host arrays. There is no general host-parked multi-session lineage cache with whole-session LRU and sparse anchors for the target model's KV/state, so many idle conversations compete for VRAM instead of spilling to host RAM.
- **Revisit plan:** Prototype a host spill tier for the existing prefix-cache checkpoints (start with Qwen4ExpPrefixCache segments plus private recurrent/conv state): serialize idle checkpoint state into a bounded host arena, evict by whole-session LRU with optional sparse prefix anchors, and restore with H2D copies into a fresh runner. First measure restore latency vs re-prefill for returning sessions and host bytes; gate exact logits/state, bounded device memory, and no regression for hot sessions. Do not prefetch before the next turn (the entry prices that as a loss) and include private GDN/conv/PLE state, not just KV.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_prefix_cache.py`; `hipengine/runtime/qwen35_gguf_nextn.py`; `hipengine/kvcache/tiering.py`; `docs/reference/AGENTIC.md`
- **Corpus source:** `~/inference-optimization/techniques/kv-cache/multi-session-prefix-cache-host-parking.md`

#### launch-fusion

#### `fused-gated-attention-call` — One fused kernel per gated-attention call (QK-norm, RoPE, FP8 KV write, split-KV attention, merge, norm-gate) (P2, confidence: medium)

- **Applies to:** Muse Glimmer / Qwen4Exp QSA gated attention decode
- **Why / evidence:** The source fuses QK-norm, RoPE, KV write, split-KV attention, merge and sigmoid gate into one launch (attention block 25→9 us sliding, 39→17 us full on H200), while hipEngine still splits Qwen4Exp QSA into `qsa_sparse_attention` + separate `qsa_gate_context` (and Muse Glimmer into `qk_norm_rope_kv_append` + attention-with-optional-gated-combine).
- **Revisit plan:** Start with Qwen4Exp QSA decode: fuse the sigmoid gate/context epilogue into `qsa_sparse_attention_paged_bf16_*` (or the ordered values pass) while preserving the exact `context/(1+expf(-gate))` expression and optional F16 mirror; alternatively fuse Muse Glimmer prep into attention. First measure per-layer launch share and write a bitwise/FP64 test; gate is operator + model quality; pitfalls: register pressure in the attention loop, split-K merge ordering, preserving the unfused fallback.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/runtime/qwen4_exp_runner.py`; `hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/launch-fusion/fused-gated-attention-call.md`

#### linear-attention-ssm

#### `gdn-in-kernel-prefix-snapshot` — In-kernel GDN prefix-cache snapshot at chunk boundaries (P2, confidence: medium)

- **Applies to:** framework hybrid prefix cache; Qwen4Exp/Qwen35 GGUF GDN+conv prefill
- **Why / evidence:** hipEngine's prefix cache is on by default (`PREFIX_CACHE_DEFAULT='radix'`), but Qwen4ExpServingPrefix cuts the prefill chunk at a prefix boundary (`_prefix_chunk_length`) and `Qwen4ExpPrefixCache.capture` copies private state with D2D `memcpy`; Qwen35 GGUF prefix snapshots also copy state out of the session. The source wrote carried GDN/conv state at the boundary chunk directly into the reserved snapshot slot, avoiding the split and copy (first token 28->19.6 ms on RTX 5090). This generalizes to every hybrid prefix cache that captures recurrent/conv state.
- **Revisit plan:** Add an optional snapshot-target pointer to Qwen4Exp row-split prefill/conv kernels and Qwen35 GGUF GDN/conv prefill so a boundary chunk writes its carried state (and conv tail window) straight into the reserved snapshot buffer; remove the boundary chunk split and post-step D2D copy on that path while keeping the existing capture copy as fallback. Gate bit-exact restore vs cold prefill and prefix-reuse telemetry; pitfalls: snapshot slot ownership/eviction, 4-token recurrence cycle alignment, MTP draft state, and multi-boundary chunks. Generalizes to all hybrid prefix caches.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_prefix_cache.py`; `hipengine/generation/qwen4_exp_serving_prefix.py`; `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/conv.hip`; `hipengine/runtime/qwen35_gguf_runner.py`; `hipengine/kvcache/radix.py`
- **Corpus source:** `~/inference-optimization/techniques/linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md`

#### `replay-ssm-verify-rollback` — ReplaySSM: read-only recurrent state during verify, replay accepted tokens (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Qwen4Exp/Qwen35 GDN speculative verify
- **Why / evidence:** hipEngine speculative verify writes per-token recurrent/conv state snapshots (`state_rows` in Qwen4Exp `gdn_prefill_rowsplit_state_rows_f32`, chain/tree tloop states in `gdn.hip`) and commits selected rows through pointer tables (`dflash_commit.hip`); the source's ReplaySSM instead keeps committed state read-only, records compact FP32 (k,v,g,beta) rows and replays only accepted tokens in one batched launch, saving -468 MiB and -135 us/step at M=8 with byte-identical state. hipEngine has no replay-record/replay kernel; the mechanism generalizes to all GDN verify paths.
- **Revisit plan:** Implement a registered replay-record producer and batched replay kernel for Qwen4Exp/Qwen35 GDN verify, keeping snapshot `state_rows` as fallback: record FP32 k/v/g/beta per accepted-capable token per layer, leave committed state read-only during verify, then replay accepted tokens into committed state after acceptance (optionally overlapping commit behind drafting). Gate byte-exact state/KV/logits vs snapshot rollback for every acceptance count 0..M and verify step wall/VRAM; pitfalls: FP32 records are required for exactness (source Metal BF16 drifted), conv/PLE rollback still needs snapshots, chain/tree parent-child ownership, graph capture. Generalizes to all GDN speculative verify.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/gdn.hip`; `hipengine/kernels/hip_gfx1100/speculative/dflash_commit.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/linear-attention-ssm/replay-ssm-verify-rollback.md`

#### low-level-gpu

#### `atomics-off-lockstep-path` — Keep global atomics and work claims off the lockstep warp (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 cross-block completion/barrier kernels; all model families
- **Why / evidence:** Many hipEngine cross-block handoff kernels have thread 0 issue atomicAdd/atomicExch completion updates and then __syncthreads(), so all warps wait on a full device-atomic round trip (moe/router.hip, linear/laguna_f16_projection.hip, attention/laguna_kv_attention.hip, quant/paro_awq_gemv.hip). The technique measured 2.8-3 us per-launch losses from lockstep-warp atomic claims on H200; the portable fix is to put claims on a non-lockstep warp or prefetch the claim one step ahead. Generalizes across model families, not model-specific.
- **Revisit plan:** Pick one hot completion-counter kernel (e.g., Laguna f16 projection/attention or the persistent Qwen4Exp NextN barrier path), measure atomic/barrier latency with and without moving the claim off the lockstep warp or prefetching the next claim, and inspect ISA for aggregation/extra shuffles. Keep bit-exact/ordering gates; do not add a model-specific gate. Pitfall: gfx11 atomic and fence costs differ from H200, so qualify on gfx1100 and gfx1151 and keep the existing strict/fallback route.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/moe/router.hip`; `hipengine/kernels/hip_gfx1100/linear/laguna_f16_projection.hip`; `hipengine/kernels/hip_gfx1100/attention/laguna_kv_attention.hip`; `hipengine/kernels/hip_gfx1100/quant/paro_awq_gemv.hip`; `benchmarks/EXPERIMENTS.md 2026-12-19 persistent launch`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/atomics-off-lockstep-path.md`

#### `branch-free-loads-before-branches` — Issue loads before any branch; branch-free selects (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 hot loops (RMSNorm, GDN recurrent, attention decode, quant GEMV); all model families
- **Why / evidence:** The mechanism is portable to AMDGPU/LLVM (measured on MI325X and RTX 5090: RMSNorm 4.2->3.4 us a row, GDN recurrent 15.0->9.5 us at one sequence) and targets hipEngine’s many branchy scalar loops (norm/rmsnorm.hip, linear_attn/gdn.hip, paged_attn_decode.hip). RDNA3-TUNING-GUIDE.md §5.4/§5.12 asks for s_waitcnt and invariant/control-work inspection but does not require loading unconditionally before branches; the technique’s conv and decode-attention attempts regressed, so this must be measured per kernel.
- **Revisit plan:** Audit hot loops in norm/rmsnorm.hip, linear_attn/gdn.hip and paged attention decode for branches between global/LDS loads and uses or short-circuit && selects; hoist flags/type branches or load in-bounds unconditionally, and compare ISA s_waitcnt grouping plus bit-exact outputs. Gate per kernel and keep the generic branchy fallback; do not generalize a win from one kernel. This is shared across all models using these kernels, not model-specific.
- **hipEngine pointers:** `docs/RDNA3-TUNING-GUIDE.md §5.4`; `docs/RDNA3-TUNING-GUIDE.md §5.12`; `hipengine/kernels/hip_gfx1100/norm/rmsnorm.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/gdn.hip`; `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/branch-free-loads-before-branches.md`

#### `relaxed-poll-single-acquire` — Relaxed counter retries with one acquire on success (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 software grid barriers/completion counters; all models with cooperative/persistent stages
- **Why / evidence:** hipEngine spin waits poll with atomicAdd(...,0) in a loop and fence after success (quant/paro_awq_gemv.hip barrier-ready loop, moe/router.hip completion gate, linear/laguna_f16_projection.hip completion counters). The technique measured a small real win on H200 and explains per-retry cache-invalidate cost; on gfx11 the polling ISA/fence cost should be measured, especially for the persistent NextN software-barrier path.
- **Revisit plan:** Start with one software barrier/completion wait (e.g., paro_awq_gemv.hip rotate barrier or the persistent Qwen4Exp NextN barrier), replace the per-retry atomic read with a relaxed device-scope load/atomic and issue one acquire fence after the match, and check ISA and barrier latency. Preserve ordering and add stress/bit-exact tests; keep the old path if the gain is subfloor. Generalizes to all cooperative/persistent families, not model-specific.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/quant/paro_awq_gemv.hip`; `hipengine/kernels/hip_gfx1100/moe/router.hip`; `hipengine/kernels/hip_gfx1100/linear/laguna_f16_projection.hip`; `benchmarks/EXPERIMENTS.md 2026-12-19 persistent launch`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/relaxed-poll-single-acquire.md`

#### `release-atomic-instead-of-threadfence` — Minimize fences: CTA barrier plus one release atomic instead of __threadfence (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 cross-block publish/completion kernels; all model families
- **Why / evidence:** Many hipEngine kernels currently publish results with __threadfence() plus a thread-0 atomicAdd/atomicExch (moe/router.hip, linear/laguna_f16_projection.hip, attention/laguna_kv_attention.hip, quant/paro_awq_gemv.hip, gemma4/gemma4_norm.hip). The technique shows CTA barrier plus one release-ordered atomic can replace per-warp/whole-device fences and that source-level fence rewrites can still leave MEMBARs; on gfx11 the fence lowering must be checked in ISA, and this generalizes across model families.
- **Revisit plan:** Audit one hot cross-block publish path (e.g., Laguna f16 projection completion or router gate) and replace __threadfence() + relaxed atomic with CTA barrier + release-ordered atomic (or explicit acquire on the consumer), counting fence/MEMBAR instructions in ISA and testing cross-block visibility with stress/bit-exact gates. First verify what __threadfence() lowers to on gfx11 and whether release semantics are supported by the HIP compiler. Keep strict/fallback and do not gate by model identity.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/moe/router.hip`; `hipengine/kernels/hip_gfx1100/linear/laguna_f16_projection.hip`; `hipengine/kernels/hip_gfx1100/attention/laguna_kv_attention.hip`; `hipengine/kernels/hip_gfx1100/quant/paro_awq_gemv.hip`; `hipengine/kernels/hip_gfx1100/gemma4/gemma4_norm.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/release-atomic-instead-of-threadfence.md`

#### `template-trip-count-instead-of-predicated-mma` — Template the per-item tile count instead of if(i<n) around MMA (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 WMMA prefill/MoE and multi-row verifier kernels; all model families using WMMA
- **Why / evidence:** The technique gives +14.3% geomean on an H200 MoE W4A16 board by replacing if(i<n) predicated MMA/LDS with exact per-tile-count instantiations; hipEngine’s WMMA prefill/MoE owners (quant/qwen4_exp_routed_f16.hip, gguf_nvfp4_selected_wmma.hip, gguf_q4_k_selected_prefill.hip, wmma/paro_awq_wmma.hip) still have runtime tail/padding guards in inner loops. RDNA3-TUNING-GUIDE.md §5.4 explicitly says bounds-check specialization is a candidate but measured both directions on Q8_0 dense-wide (up to 3x loss on gfx1100, up to 1.2x gain on gfx1151), so this must be per-arch/shape measured.
- **Revisit plan:** Pick one WMMA MoE/prefill owner with a runtime if(row < n)/tail guard around WMMA or LDS loads; instantiate exact tile-count inner loops (1..NT) and dispatch once per work item, retaining the generic tail. Compare full and tail shapes on gfx1100 and gfx1151, check code size/ICC and VGPR/scratch, and keep only complete-wall wins. Generalizes across all WMMA prefill/MoE/verifier families, not model-specific.
- **hipEngine pointers:** `docs/RDNA3-TUNING-GUIDE.md §5.4`; `hipengine/kernels/hip_gfx1100/quant/qwen4_exp_routed_f16.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_nvfp4_selected_wmma.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_selected_prefill.hip`; `hipengine/kernels/hip_gfx1100/wmma/paro_awq_wmma.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/template-trip-count-instead-of-predicated-mma.md`

#### methodology

#### `aa-calibrated-keep-rule` — A/A-calibrated keep rule with memory-placement pads (P2, confidence: high)

- **Applies to:** kernel/engine microbenchmark A/B on gfx1100 and gfx1151, especially latency-bound small shapes
- **Why / evidence:** hipEngine requires interleaved order-swapped runs and a median of measured runs, and its docs warn about small-shape noise, but the harness has no A/A-derived keep floor, random memory-placement pads, or fresh-confirmation rule. A/A-calibrated floors and placement randomization directly address the documented small-shape timing noise and prevent keeping sub-noise kernel changes.
- **Revisit plan:** Add a reusable A/A calibration step to the microbenchmark/A-B harness: run incumbent against itself across several random placement pads, derive a floor from the A/A spread (with a small minimum), then require a candidate median gain above the floor, agreement across runs, and a fresh confirmation set. First step: extend an existing paired harness (for example gemma4_amortized_ab.py or qwen4exp_profile_repeatability.py) with placement pads and an A/A report. Gate: A/A floor is recorded before judging candidates; pitfalls: cost (extra runs), and placement pads must be large enough to move buffers across L2 slices without OOM. Generalization: framework-wide benchmark mechanism; currently only isolated model-specific A/A smokes exist, so generalize the harness rather than adding another model-specific script.
- **hipEngine pointers:** `docs/OPTIMIZATION.md`; `docs/BENCHMARK.md`; `scripts/qwen4exp_profile_repeatability.py`; `scripts/gemma4_amortized_ab.py`; `scripts/qwen35_batch_correctness.py`
- **Corpus source:** `~/inference-optimization/techniques/methodology/aa-calibrated-keep-rule.md`

#### `correctness-soak-failure-rate` — Correctness soak tests to estimate official failure rate (P2, confidence: medium)

- **Applies to:** kernel/operator tolerance gates across all backends and quant classes; framework-wide quality tooling
- **Why / evidence:** The technique estimates the per-run failure probability of a tolerance gate from the tail of observed margins rather than treating a few passing checks as proof of low risk. hipEngine operator gates use deterministic fixed shapes and report max errors, but do not soak fresh inputs or fit a failure tail, so a near-bound kernel (for example a new low-bit codec or WMMA association) can pass local checks and still fail rarely on other inputs.
- **Revisit plan:** Add a soak mode to the operator-gate tooling that generates many fresh inputs across shapes, records each check margin to its bound, and reports the closest margin plus a tail-based failure estimate and confidence interval; run it for kernels whose error sits near a class bound. First step: implement the margin recorder for one representative quantized linear kernel and compare against the existing fixed-shape gate. Gate: estimated per-run failure probability and tightest margin are reported; pitfalls: preserve the existing deterministic gate and use fresh, seeded inputs, not the candidate as oracle. Generalization: framework-wide operator-gate mechanism; applies to all models/quant classes, not one model.
- **hipEngine pointers:** `docs/EXECUTION-PROFILES.md`; `docs/TESTING.md`; `hipengine/kernels/cpu_reference/`
- **Corpus source:** `~/inference-optimization/techniques/methodology/correctness-soak-failure-rate.md`

#### `cross-publisher-eval-scale-normalization` — Cross-score published quants on one eval scale (P2, confidence: high)

- **Applies to:** quality evaluation of external GGUF/quants and published competitor claims; all model families
- **Why / evidence:** Published quant quality numbers use different eval sets and token positions, so a competitor headline cannot be compared directly with hipEngine results. hipEngine has a cross-engine quality comparator and a task/quality gate, but not a generic procedure or tool that re-scores competitor files on one fixed teacher-logit battery and one engine build.
- **Revisit plan:** Document and add a small script/mode that scores a list of external quant files on one committed teacher-logit fixture with one engine build, reports top-k KL/top-1/PPL and teacher-mass, and records file hashes and eval-set identity; use it before setting a competitor target. First step: reuse the existing teacher-logit fixture/format from quality_gate or gemma4_teacher_forced_gate and add a multi-file scoring wrapper. Gate: same fixture/build across files; pitfalls: match scored positions (for example llama.cpp second-half scoring) and never compare a local number with a publisher number without re-scoring. Generalization: framework-wide quant evaluation; applies to every model/quant, not just one model card.
- **hipEngine pointers:** `scripts/cross_engine_quality_gate.py`; `scripts/quality_gate.py`; `scripts/gemma4_bf16_teacher.py`; `docs/EXECUTION-PROFILES.md`
- **Corpus source:** `~/inference-optimization/techniques/methodology/cross-publisher-eval-scale-normalization.md`

#### `early-eot-output-gate` — Per-request early-EOT output gate vs stock (P2, confidence: high)

- **Applies to:** serving/load quality gate; all chat models; ignore_eos and speculative serving
- **Why / evidence:** The technique catches decode-path damage that exact teacher-forced checks can miss: long runs of special tokens or early answer termination under ignore_eos, compared against stock at the same load. hipEngine load/soak gates already compare generated token IDs against a same-owner oracle under ignore_eos, but do not report the damaged-run/usable-length diagnostic or a stock-relative usable-length floor.
- **Revisit plan:** Add a small, shared request-damage/usable-length helper to the serving load and soak harnesses (run of >=32 identical special tokens; usable length before the run; compare mean usable length and damaged count against a same-box stock/reference arm), and wire it into gguf_production_load_gate and the HTTP soak scripts. First step: add unit tests over synthetic token IDs, then run one real load gate and inspect the new fields. Gate: no 1-user damage and no meaningful usable-length drop; pitfalls: normal short special runs (pairs/triples) must not be flagged, and stock itself can end early at high concurrency so compare load-matched arms. Generalization: framework/serving-layer mechanism; currently absent across hipEngine, not model-specific.
- **hipEngine pointers:** `scripts/gguf_production_load_gate.py`; `scripts/qwen4exp_http_soak.py`; `scripts/qwen38_int8_server_context_soak.py`; `docs/TESTING.md`
- **Corpus source:** `~/inference-optimization/techniques/methodology/early-eot-output-gate.md`

#### `gdn-output-gate-type-from-checkpoint` — Read the GDN output gate type from the checkpoint config (sigmoid, not SiLU) (P2, confidence: high)

- **Applies to:** GDN/linear-attention loaders and kernels; Qwen3.5 and Qwen4Exp families first, all future GDN checkpoints
- **Why / evidence:** hipEngine already has the correct activation per family: Qwen3.5 GDN kernels use SiLU for the output gate while Qwen4Exp kernels use sigmoid, and the CPU references match each family. The remaining gap is that the gate type is hard-coded in model/kernel variants rather than read and validated from checkpoint config/metadata, so a sibling checkpoint with a different output_gate_type would silently run the wrong activation.
- **Revisit plan:** Add an optional typed output_gate_type field to the GDN config/metadata path (where the checkpoint or GGUF provides it), validate it against the family default, and pass the activation as a kernel/reference parameter or select the registered sigmoid/SiLU variant explicitly; keep the family default when the key is absent. First step: inspect Qwen3.5/Qwen4Exp GGUF metadata and config.json for the field, add loader + CPU-reference tests for both sigmoid and silu. Gate: CPU-reference/operator parity for both activations; pitfalls: wrong activation is silent, so reject unknown values and never infer from model name. Generalization: currently split across two model-specific kernel families; make it a shared GDN loader/registry capability that all linear-attention models inherit.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/gdn.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/cpu_reference/qwen4_exp.py`; `hipengine/loading/qwen4_exp_gguf.py`
- **Corpus source:** `~/inference-optimization/techniques/methodology/gdn-output-gate-type-from-checkpoint.md`

#### `perf-regression-check-per-gpu-baselines` — Quick perf regression check against per-GPU baselines (P2, confidence: high)

- **Applies to:** all GPU architectures (gfx1100/gfx1151, cuda_sm120a) and all models; framework-wide regression harness
- **Why / evidence:** hipEngine has a detailed Qwen4Exp canonical-AR rate-regression checker and many targeted microbenchmarks, but no compact per-GPU baseline check that reruns quantized matmul, attention, linear-attention and short serving workloads and fails only on a confirmed slowdown. A stored baseline per GPU model would catch quiet cross-shape regressions before a full model benchmark.
- **Revisit plan:** Create a small per-GPU baseline runner over existing microbench entry points (representative quantized linear shapes, attention, GDN/linear-attention, short c1/cN load), store baseline JSON keyed by GPU architecture and model/quant, measure best-of-two and re-measure failures once before failing. First step: inventory existing scripts that already emit those timings and add a thin aggregator with a per-GPU baseline file. Gate: catches an intentional slowdown on a second measurement without flaking; pitfalls: tolerances must be wide enough for shared-host noise and baselines must be refreshed after accepted wins. Generalization: framework-wide, explicitly per GPU architecture rather than per model; currently only Qwen4Exp has a model-specific rate check.
- **hipEngine pointers:** `scripts/qwen4exp_rate_regression_check.py`; `benchmarks/HARNESSES.md`; `scripts/benchmark_matrix.py`; `scripts/bench_env_preflight.py`
- **Corpus source:** `~/inference-optimization/techniques/methodology/perf-regression-check-per-gpu-baselines.md`

#### `position-bucketed-long-context-kl` — Per-position / long-window KL with domain breakdown and bootstrap CIs (P2, confidence: medium)

- **Applies to:** long-context models (Qwen4Exp/Flash-Next, Qwen4-35B-A3B, Gemma 4, Laguna) and quant/KV evaluation
- **Why / evidence:** The technique separates long-context degradation caused by an engine/state bug from low-bit weight damage by comparing per-position KL buckets on long windows and fresh short cuts of the same tokens. hipEngine long-context gates check retrieval/NLL and aggregate KL, but do not report per-position buckets or window-vs-cut comparisons.
- **Revisit plan:** Extend the teacher-forced long-context evaluator to emit per-position KL/top-1 and NLL in buckets (for example 0-16, 16-64, 64-256, 256-512, 512+) plus per-domain summaries, and run the same last-N tokens inside a long window and as a fresh short cut. First step: add position metadata and bucketed aggregation to the existing quality_gate / long-context capture path. Gate: buckets plus aggregate pass; pitfalls: teacher top-k truncation must be reported, and free-running decode is not a fair comparison. Generalization: framework-wide long-context quality mechanism; currently aggregate long-context gates exist for some families, but the bucketing should be shared across all long-context models.
- **hipEngine pointers:** `scripts/quality_gate.py`; `scripts/qwen4exp_long_context_gate.py`; `hipengine/benchmark/execution_profiles.py`; `scripts/gemma4_kl_row_report.py`
- **Corpus source:** `~/inference-optimization/techniques/methodology/position-bucketed-long-context-kl.md`

#### model-specific

#### `engram-prefill-chunk-dedup-and-prefetch` — Engram prefill: per-chunk row dedup and chunk-start prefetch (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Hy4 SSD Engram and Qwen4Exp PLE prefill
- **Why / evidence:** Hy4 `EngramRowReader.read_rows` already dedups unique rows per call (`np.unique` + buffered pread) and Qwen4Exp PLE stages a chunk through its pinned ring, but neither hashes/gathers both Engram layers' (or next chunk's) rows on a helper thread at chunk start to overlap the layer loop; Qwen4Exp PLE overlap is decode-only (stage after preceding layers). The source gained +3.9-9.4% cold and +1.5-2% warm 8K prefill with byte-identical logits from chunk-start prefetch plus per-chunk dedup.
- **Revisit plan:** First profile Hy4 SSD-backed Engram prefill and Qwen4Exp PLE prefill gather wait per chunk. Add chunk-start helper-thread prefetch into pinned staging (gather both Engram layers / PLE rows for the chunk while the GPU runs the layer loop), reusing existing row dedup and the PLE staging ring. Gate byte-identical logits, prefix/ngram state ordering, and pinned-memory/thread lifetime; pitfalls: host GIL/thread scheduling, page-cache cold/warm variance, cancellation. Generalizes to off-GPU table readers (Hy4 Engram, Qwen4 PLE).
- **hipEngine pointers:** `hipengine/loading/hy4_engram.py`; `hipengine/loading/qwen4_exp_materialize.py`; `hipengine/runtime/qwen4_exp_runner.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/engram-prefill-chunk-dedup-and-prefetch.md`

#### `low-rank-hyper-connection-tensor-core-kernels` — Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M) (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Qwen4Exp/Qwen3.8-Flash-Next verify (M=2-8) hyper-connections
- **Why / evidence:** hipEngine Qwen4Exp GR has fused epilogues, F16 WMMA for prefill rows>256 (`q8_0_gr_up_mean_kernel`, dense-wide) and gfx1151 singleton DPP decode (`gr_decode` down/up-mean k256 DPP), but small-M verify (rows 2-8) still uses pack8/scalar paths. The source's BF16/INT8 MMA small-M paths cut hyper-connection time 4.58->2.20 ms per M=8 verify step on RTX 3090, and Qwen4-35B MTP/DFlash2 verify is a production target on W7900/gfx1100.
- **Revisit plan:** First profile Qwen4-35B/Qwen3.8-Flash-Next MTP/DFlash2 verify rows 2-8 on gfx1100/gfx1151 and measure GR/HC share. Add registered small-M WMMA (F16/BF16 or int8 WMMA with FP32 accumulate) variants for GR down/inject and up/mix at rows 2-8, keeping scalar/DPP T=1 and strict fallback. Gate model quality (changed arithmetic vs FP32 pack8; KL/top-1 under production gate) and verify step wall; pitfalls: small-M tile efficiency/occupancy, register/LDS pressure, quality envelope, graph capture. Generalizes to HC/GR families.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/fused/qwen4_exp_gr.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip`; `hipengine/runtime/qwen4_exp_runner.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/low-rank-hyper-connection-tensor-core-kernels.md`

#### moe

#### `heaviest-first-atomic-moe-work-queue` — Heaviest-first atomic MoE work queue (P2, confidence: medium)

- **Applies to:** skewed grouped MoE prefill across Qwen3/Qwen4Exp/NemoChonk/Gemma4/Hy4
- **Why / evidence:** hipEngine's grouped prefill launches a static tile grid with no persistent work queue, so skewed routing leaves a tail and per-launch ramp; the source gained +4.5% on every H200 shape with a single atomic claim counter ordered heaviest-first. The queue mechanism is portable to gfx11 persistent WMMA CTAs without TMA or PDL.
- **Revisit plan:** Generalization: proposed as a framework-level grouped-MoE prefill scheduler, not a Qwen4Exp-only kernel; it applies to every grouped MoE family (Qwen3, Qwen4Exp, NemoChonk, Gemma4, Hy4) and the registry dispatch layer, and is not inherently model-specific. First step: profile Qwen4Exp/NemoChonk prefill per-tile tail and skew on gfx1151/gfx1100, then prototype a persistent WMMA grouped gate/up and down kernel that claims (expert, tile) items from one atomic counter ordered by expert row count. Pitfalls: gfx11 has no PDL so kernel chaining is a normal stream boundary; batch claims lost 3.5-18.5% in the source; per-row arithmetic and fixed-order combine must stay deterministic; queue counter must be graph-replay-safe.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/moe/group_scatter.hip`; `hipengine/runtime/qwen4_exp_runner.py`; `docs/QWEN4EXP-OPTIMIZATION-LEDGER.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/heaviest-first-atomic-moe-work-queue.md`

#### `per-expert-token-tile-selection` — Per-expert token-tile width selection in grouped MoE (P2, confidence: medium)

- **Applies to:** Qwen4Exp routed F16 and other grouped MoE prefill
- **Why / evidence:** Qwen4Exp routed F16 currently chooses one macro tile width per launch from the mean expert bucket (gate-up 64/128; down 16/48/64), so hot experts with many rows re-decode weights across multiple tiles while tiny experts use the same width. The source's cohort/remainder tile selection gained 1-2.7% on turn-4 prefill; hipEngine's ledger closed only the exact 16-row tile-count variant (EG-4), not mixed macro-width cohorts for routed F16.
- **Revisit plan:** Generalization: currently proposed for Qwen4Exp routed F16 (the only path with selectable 16/48/64/128 macro tiles), but the per-expert/cohort tile-width mechanism generalizes to Qwen3 MoE, Gemma4, Hy4 and NemoChonk grouped prefill and belongs in the grouped-MoE planner/registry rather than a model kernel; not inherently model-specific. First step: capture real per-expert row histograms for Qwen4Exp p512/p1024/p4096 and price weight re-decode vs padding; if material, build a mixed-cohort tile map/launch (e.g. hot experts to 128-row tiles, remainder to 16/64) and A/B full prefill with the quality gate. Pitfalls: do not reopen unchanged EG-4 16-row tile-count work; mixed tile widths need either separate cohort launches or per-tile width encoding; preserve per-row arithmetic and fixed-order combine; measure launch/map overhead.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_runner.py`; `hipengine/kernels/hip_gfx1100/quant/qwen4_exp_routed_f16.hip`; `docs/QWEN4EXP-OPTIMIZATION-LEDGER.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/per-expert-token-tile-selection.md`

#### multi-gpu

#### `nccl-free-allreduce-via-mapped-host-memory` — NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs (P2, confidence: high)

- **Applies to:** planned dense TP2 on gfx1100 over PCIe without P2P
- **Why / evidence:** Replaces NCCL/RCCL host-staged TP all-reduce with mapped write-combined pinned host buffers, stream flags, and fused residual/norm readers inside a dual-GPU graph; q38x beat vLLM NCCL TP2 on the same no-P2P 2x3090 box (89.6 vs 76.5 tok/s long-context decode, 951.7 vs 740-913 prefill). hipEngine's TP2 plan uses RCCL first and screens peer-copy/local-sum only if measured latency justifies it, making this the concrete fallback transport.
- **Revisit plan:** Benchmark RCCL vs a mapped-host all-reduce on the target gfx1100 pair at 1-row and prefill payloads; if mapped host wins, start with BF16 exchange and fused add/residual/norm, separate coherent flags from WC payload, use 128-bit stores, and one-shot pull shared inputs into local VRAM. Qualify Q8_0 thresholds against verification-width KL and stress dual-GPU graph replay.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md`

#### `tensor-parallel-tp2-over-pcie` — Tensor parallel TP=2 over PCIe without P2P (viable for a dense 27B, rejected for small-active MoE and for MLA q/o splits on x4) (P2, confidence: high)

- **Applies to:** planned dense TP2 on gfx1100 W7900 + 7900 XTX over PCIe
- **Why / evidence:** hipEngine has a closed TP2 design campaign for Qwen3.8-27B on W7900 + 7900 XTX but no runtime (empty distributed package, API advertises world_size 1); this entry supplies the cost model and measured topology tradeoffs. It shows TP2 works for a dense 27B over no-P2P PCIe but is rejected for small-active MoE (80+ all-reduces/token) and MLA q/o splits on x4 due all-reduce latency.
- **Revisit plan:** Start with Packet 0: measure topology, peer access, and RCCL/alternative collective latency at 1-row and prefill sizes on the actual W7900/7900 XTX pair, then derive the per-layer break-even before implementing full TP2. Gate dense TP2 AR first, keep KV replicated per plan, count all reduction points per token, and do not expand into MoE TP.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/tensor-parallel-tp2-over-pcie.md`

#### numerics

#### `avoid-slow-libm-and-fp64-in-hot-kernels` — Avoiding slow libm transcendentals and FP64 in hot kernels (P2, confidence: medium)

- **Applies to:** Qwen4Exp/Qwen3.5 GDN, router, RoPE and softplus/sigmoid hot paths on gfx11
- **Why / evidence:** hipEngine's GDN recurrent/prefill kernels call `log1pf(expf(...))` in softplus and `expf` per head/token, and QSA rotary calls `powf`/`sinf`/`cosf` per element; the source measured libm log1pf ~267-270 ns and FP64/libm transcendentals dominating GDN on MI325X/RTX 3090. Replacing these with stable FP32 fast approximations/hoisted per-head values and verifying no FP64 remains is a direct hot-path candidate.
- **Revisit plan:** Generalization: currently identified in Qwen4Exp GDN/router/RoPE, but this is a framework-wide scalar-math hygiene mechanism for every GDN/linear-attention, softmax, softplus, sigmoid and rotary kernel across models and backends; not inherently model-specific. First step: profile GDN recurrent/prefill and router/rope kernels on gfx1151/gfx1100 to separate libm/FP64 cost from memory work; replace softplus `log1pf(expf)` with the stable `__expf` + small-e series/`__logf` form or a cheap FP32 series, hoist per-head decay/beta where possible, and precompute inverse frequencies instead of `powf`. Pitfalls: no global `--use_fast_math`, keep router/top-k decisions exact, keep prefill/decode arithmetic consistent where parity is claimed, and validate with operator + model-quality gates.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/moe/router.hip`
- **Corpus source:** `~/inference-optimization/techniques/numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md`

#### `fold-softmax-scale-log2e-into-scores` — Folding sm_scale and log2(e) into Q or scores for ex2-based softmax (P2, confidence: high)

- **Applies to:** attention kernels across Qwen4Exp/Gemma4/NemoChonk/DMS/dense paths
- **Why / evidence:** hipEngine attention kernels broadly call `expf` with per-score scaling and mask checks in inner loops, while the source's base-2 score formulation (scale*log2e folded into Q or score FFMA, hardware ex2, edge-only causal mask, -inf-free rows) was exact and gave 109->130 TFLOPS on RTX 5090 prompt attention. This is a framework-wide attention softmax change with no model gate.
- **Revisit plan:** Generalization: framework-wide attention-numerics mechanism, not model-specific; it applies to every attention kernel/backend (Qwen4Exp QSA, Gemma4, NemoChonk, DMS, dense flash, decode/prefill) and belongs in shared attention templates/registry variants. First step: pick the highest-cost attention kernel(s) on gfx1151/gfx1100 (Qwen4Exp QSA/dense and NemoChonk/Gemma4), fold sm_scale*log2e into the Q or score FFMA, keep running max in log2 units, use hardware ex2, elide -inf checks and causal-mask code on interior tiles, and verify exact/quality-gate parity. Pitfalls: folding changes rounding slightly (one fewer multiply), keep strict fallback; masked scores must be exact -inf; do not pre-scale an FP8 query (gfx11 has no FP8 tensor cores anyway); measure end-to-end attention, not just one shape.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`; `hipengine/kernels/hip_gfx1100/attention/dense_flash_prefill.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/numerics/fold-softmax-scale-log2e-into-scores.md`

#### `tf32-error-bound-rescore-topk` — Two-pass TF32 block scoring with error-bound rescoring near the top-k cutoff (P2, confidence: medium)

- **Applies to:** Qwen4Exp/Qwen3.8 QSA sparse-attention block scoring at long context
- **Why / evidence:** Qwen4Exp/Qwen3.8 QSA scores every pooled key block to pick top-k blocks, and hipEngine's indexer scores are FP32; at 128K-256K the source's single-pass tensor-core score + rigorous error bound + exact rescore of ambiguous blocks gained +2.2-5.2% prompt throughput with identical greedy IDs. gfx11 has no TF32 MMA, but the same two-pass bound mechanism maps to F16/BF16 WMMA (or split compensated WMMA) with FP32 rescore near the cutoff.
- **Revisit plan:** Generalization: currently aimed at Qwen4Exp/Qwen3.8 QSA block scoring, but the two-pass exact-top-k mechanism generalizes to any sparse-attention block scorer that needs exact selection (shared attention/indexer layer, all backends), not one model; only block geometry and precision class are model-specific. First step: profile QSA block-score + top-k kernels at 32K/128K/256K on gfx1151/gfx1100; derive a rigorous error bound for F16/BF16 WMMA (or a compensated split) against the FP32/3x scorer, rescore only blocks whose interval straddles the top-k cutoff, and verify identical selected cells/order/ties and quality gate. Pitfalls: no TF32 on gfx11; bound must cover accumulation/relu/head-sum error; candidate-list capacity and full-rescore fallback; tail/dead key scored separately; source gains are only at >=128K, so don't gate on 32K.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `docs/QWEN4EXP-OPTIMIZATION-LEDGER.md`; `docs/campaigns/QWEN3.8-FLASH-NEXT-PERFORMANCE-CAMPAIGN.md`
- **Corpus source:** `~/inference-optimization/techniques/numerics/tf32-error-bound-rescore-topk.md`

#### offload-memory

#### `background-page-cache-prewarm-mmapped-tables` — Background page-cache pre-warm of large mmapped tables (P2, confidence: high)

- **Applies to:** gfx1100/gfx1151 Qwen4Exp PLE mmap table, long-lived serving
- **Why / evidence:** hipEngine already maps the PLE table lazily and exposes an opt-in synchronous warm sweep (HIPENGINE_QWEN4_EXP_PLE_WARM=1) that removes cold-gather faults but blocks load for ~15 s; the technique replaces that with a background thread announcing/touching pages, matching the measured startup-vs-serving tradeoff. Note hipEngine measured MADV_WILLNEED/POSIX_FADV_WILLNEED ineffective on its btrfs/compressed store, so the worker must perform explicit mapping reads (or a portable fallback) rather than rely on advice alone.
- **Revisit plan:** Make the existing warm_page_cache incremental and background-scheduled after load (or first request), with bounded I/O, explicit read fallback where WILLNEED is ineffective, and a telemetry gate showing cold-gather ms saved against startup/page-cache pressure. First step: A/B on gfx1100/gfx1151 Qwen4Exp with PLE on a compressed filesystem; keep the current opt-in behavior as fallback until warm-state memory pressure is qualified.
- **hipEngine pointers:** `hipengine/loading/qwen4_exp_materialize.py:Qwen4ExpPLEMMapTable.warm_page_cache`; `hipengine/runtime/qwen4_exp_runner.py:11604`; `docs/ENVS.md:851`
- **Corpus source:** `~/inference-optimization/techniques/offload-memory/background-page-cache-prewarm-mmapped-tables.md`

#### `vision-tower-host-streaming` — Vision tower weights in pinned host RAM, streamed to the GPU block by block (P2, confidence: high)

- **Applies to:** gfx1100 24 GB / multimodal vision encoders (Qwen4Exp, Gemma 4, Muse Glimmer)
- **Why / evidence:** hipEngine vision runners keep all vision weights device-resident: Qwen4Exp materializes vision weights at load even when the request is text-only, and Gemma 4/Muse Glimmer upload the full mmproj tower on first image. Streaming one or two blocks at a time from pinned host RAM would free ~1 GB of VRAM for KV/experts at a measured ~12% encode-time cost on the source hardware.
- **Revisit plan:** First measure the actual device bytes of each vision tower and peak encode scratch on gfx1100 24 GB; implement double-buffered block streaming only for the largest towers, keeping resident weights for gfx1151/48 GB where capacity is not tight. Gate on image-encode parity and end-to-end vision request latency; ensure text-only requests never pay vision materialization.
- **hipEngine pointers:** `hipengine/loading/qwen4_exp_vision_materialize.py`; `hipengine/runtime/qwen4_exp_vision.py`; `hipengine/runtime/gemma4_vision.py`; `hipengine/runtime/muse_glimmer_vision.py`; `hipengine/generation/qwen4_exp_gguf.py:300-420`
- **Corpus source:** `~/inference-optimization/techniques/offload-memory/vision-tower-host-streaming.md`

#### prefill-batching

#### `flat-token-budget-continuous-batching` — Flat token-budget continuous batching step (P2, confidence: medium)

- **Applies to:** framework serving scheduler; all models/backends on mixed prefill+decode rounds
- **Why / evidence:** hipEngine has continuous token-budget rounds (`round_prefill_token_budget`, prefill chunking, `supports_prefill_decode_same_round`), but prefill and decode execute as separate forwards/owners in the same round. The source's flat token list puts each running sequence's next token and the prompt chunks through one forward pass, sharing the model weight read; merging due decode rows into a prefill chunk forward is not implemented. This is a framework/serving-layer mechanism that would generalize to every resident runner, not a model-specific feature.
- **Revisit plan:** First profile mixed-load rounds (prefill chunk plus due decode rows) on W7900/gfx1100 and 8060S/gfx1151 and measure the separate-forward weight-read cost. Prototype appending due decode rows to the packed prefill forward using per-row KVLiveSpans/positions and state slots (Qwen35 GGUF packed layout or Qwen4Exp prefill workspace), returning decode tokens from the same forward. Gate model quality (decode rows change from GEMV to GEMM arithmetic, so strict/batch_invariant need the separate path), TTFT/ITL/aggregate throughput, and cancellation/ownership; pitfalls: graph-capture boundaries, per-row sampling, scheduler fairness. Generalizes to all model runners/framework.
- **hipEngine pointers:** `hipengine/generation/engine_loop.py`; `hipengine/generation/qwen4_exp_gguf.py`; `hipengine/generation/qwen35_gguf.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/prefill-batching/flat-token-budget-continuous-batching.md`

#### `shared-prefix-dedup-in-prefill-cohort` — Shared-prefix dedup inside a prefill batch (P2, confidence: medium)

- **Applies to:** framework prefix cache/state snapshots; Qwen35 GGUF and Qwen4Exp serving cohorts
- **Why / evidence:** hipEngine has the pieces — default radix prefix cache, Qwen35 GGUF active-row/snapshot shared-prefix admission (`admit_with_shared_prefix`, `clone_prefix_state_from`) and Qwen4Exp snapshot restore — but a simultaneous empty-cache cohort with a shared prefix is not prefilled once: Qwen4Exp restores only completed checkpoints and requires >=256 tokens, and Qwen35 active-row sharing depends on a source row reaching a boundary before peer admission. The source's equal-length cohort prefix-first pass (8x80 sharing 64 tokens computed 192 instead of 640 positions) is not automatic. This is a framework/prefix-cache mechanism that generalizes to every model with shared pages and recurrent/conv state snapshots.
- **Revisit plan:** First reproduce a simultaneous empty-cache burst (N requests sharing a >=64-token system prompt) on gfx1100/gfx1151 and measure duplicated prefix tokens/prefix telemetry. Add cohort-aware prefix-first scheduling/admission so one representative prefills the shared prefix (or publishes the boundary snapshot before peers prefill), share immutable KV pages, and clone GDN/conv/PLE state into peers; reuse `admit_with_shared_prefix`/`clone_prefix_state_from` and Qwen4Exp snapshot restore, and parameterize the 256-token minimum for short shared prefixes. Gate bit-exact logits/state, prefix telemetry, and capacity/refcounts; pitfalls: state-clone cost vs recompute for short prefixes, divergence branches, cache eviction. Generalizes to all prefix-cache models.
- **hipEngine pointers:** `hipengine/generation/qwen35_gguf.py`; `hipengine/runtime/qwen4_exp_prefix_cache.py`; `hipengine/generation/qwen4_exp_serving_prefix.py`; `hipengine/kvcache/pool.py`; `hipengine/kvcache/radix.py`; `docs/ARCHITECTURE.md`
- **Corpus source:** `~/inference-optimization/techniques/prefill-batching/shared-prefix-dedup-in-prefill-cohort.md`

#### `unread-last-layer-skip-breakable-cuda-graph` — Unread last-layer skip via conditional segments in breakable prefill CUDA graphs (P2, confidence: medium)

- **Applies to:** framework last-layer prefill tail; Qwen4Exp and Qwen35 GGUF prefill on gfx1100/gfx1151
- **Why / evidence:** hipEngine writes all K/V and only samples final rows, but the last transformer layer still runs its full post-attention path (attention output/o_proj/MoE/norm) for every prompt row on middle chunks and for non-final rows of prompt-ending chunks. The source proved the last layer's post-attention path is unread there and skipped it bit-identically (-14.6 ms/chunk median, -9 to -11 ms on ending chunks); hipEngine prefill is eager, so no breakable CUDA graph is needed, only a consumed-row last-layer tail path. This generalizes across all model runners/framework prefill.
- **Revisit plan:** First measure the last-layer post-attention share in Qwen4Exp and Qwen35 GGUF prefill profiles for middle and prompt-ending chunks. Add a consumed-row tail path in the last layer: still project/write K/V for all rows and attend over all K/V for consumed rows, but run attention output/o_proj/MoE/norm only for consumed rows (last row for a single prompt; each slot's final row in packed prefill). Gate bit-exact KV/logits (source was bit-identical), model quality, and per-chunk wall; pitfalls: MTP hidden-seed consumers and packed multi-slot final rows need all rows, so gate on capture/consumer capability and keep the full path fallback. Generalizes framework-wide.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_runner.py`; `hipengine/runtime/qwen35_gguf_runner.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/prefill-batching/unread-last-layer-skip-breakable-cuda-graph.md`

#### quant-weights

#### `fp8-weight-only-pow2-row-scales-amd` — FP8 weight-only with power-of-two per-row scales on AMD (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 FP8 dense safetensors models
- **Why / evidence:** hipEngine's F8_E4M3 safetensors loader expands FP8 weights to BF16, so decode reads twice the bytes of a weight-only FP8 path. The portable mechanism is a skinny weight-only FP8 GEMV with per-row scales and a BF16 path for larger batches; gfx11 can decode E4M3 in registers/permute without FP8 tensor cores.
- **Revisit plan:** Prototype weight-only E4M3 GEMV for one dense Llama projection using the checkpoint's per-channel scales (or pow2 row scales at load) and a BF16 large-batch fallback. First check exact E4M3 decode and scale application vs BF16 expansion, then measure decode bandwidth and A/B; watch load-time requantization quality if changing scales.
- **hipEngine pointers:** `docs/MODELS.md:67-69`; `docs/KERNELS.md:245-249`; `hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/fp8-weight-only-pow2-row-scales-amd.md`

#### `lossless-12bit-bf16-weight-codec` — Lossless fixed-length 12-bit BF16 weight codec (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 BF16 dense decode
- **Why / evidence:** A fixed-length 12-bit BF16 codec is bit-identical and cuts 25% of weight bytes with register decode, which directly targets weight-bound BF16 dense projections in hipEngine's BF16/F16 models. It needs a load-time codec with an exception trailer and a register-decode GEMV, but is not a hardware-specific trick.
- **Revisit plan:** Prototype the 12-bit BF16 codec on one BF16 dense GEMV (e.g. a Dense Llama projection): encode low byte plus per-matrix 4-bit exponent index and exception trailer, decode with PRMT/shift in registers, and require bit-identical output plus end-to-end decode A/B. Watch exception rate and decode ALU cost at rows>1; keep plain BF16 for prefill if decode loses.
- **hipEngine pointers:** `docs/MODELS.md`; `docs/KERNELS.md:245`; `hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/lossless-12bit-bf16-weight-codec.md`

#### sampling

#### `radix-select-topk-topp-threshold` — Radix-select top-k/top-p/min-p thresholds in one GPU pass, then Gumbel-max (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 native full-vocab sampler
- **Why / evidence:** hipEngine's native full-vocab top-p/min-p sampler uses a full-vocabulary bitonic tile sort, binary-search merges, and FP64 weight scans. A 4-round 8-bit radix threshold over order-preserving float keys could find exact top-k/top-p/min-p cutoffs in one pass without sorting; hipEngine should keep its counter RNG/inverse-CDF and exact lower-id tie rule rather than adopting Gumbel-max.
- **Revisit plan:** Implement a radix-select threshold kernel over FP32 logits on gfx11, preserving exact top-p prefix and lower-id tie semantics, then compare retained sets, logprobs, and fixed-seed draws against the sorted sampler on boundary fixtures. Measure isolated sampler latency at 248K vocabulary and end-to-end decode before considering replacement; keep the sorted path as fallback.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/sampling/sampler.hip:914-1110`; `docs/reference/SAMPLING.md:232-240`; `docs/reference/SAMPLING.md:503-504`
- **Corpus source:** `~/inference-optimization/techniques/sampling/radix-select-topk-topp-threshold.md`

#### `sparse-penalties-logit-bias-single-pass` — Penalties, logit_bias and grammar masks applied sparsely in one logits pass (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 native sampler processors
- **Why / evidence:** hipEngine's native processor kernel applies logit_bias, repetition/presence/frequency penalties, and suppressions in a full-vocabulary pass, and SAMPLING.md calls processor overhead real. A sparse CSR list of seen/biased token ids applied in one in-place pass (with grammar masks) would avoid probing every vocabulary entry for sparse penalties and reduce per-step processor cost.
- **Revisit plan:** Add a sparse processor kernel taking per-row CSR entries (token id, additive bias, repetition/frequency counts) plus any mask, apply it in place before selection, and compare processed logits and fixed-seed outputs exactly against the current full-vocab processor. Measure sampled latency with presence/frequency/repetition penalties and logit_bias; preserve current processor order and fallback.
- **hipEngine pointers:** `docs/reference/SAMPLING.md:199-215`; `hipengine/kernels/hip_gfx1100/sampling/sampler.hip`; `hipengine/generation/sampling.py`
- **Corpus source:** `~/inference-optimization/techniques/sampling/sparse-penalties-logit-bias-single-pass.md`

#### `structured-output-grammar-masks-llguidance` — Structured output via llguidance masks computed per row on CPU cores and applied on GPU (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 structured-output serving
- **Why / evidence:** hipEngine already compiles llguidance grammars and computes masks in `generation/grammar.py` for supported models, but the masks are applied on host logits and native GPU sampling falls back for JSON/tool constraints. Computing each row's allowed-token bitmask on host cores and uploading it once per step for application inside the GPU processor/sampler kernel removes that fallback and full-logits readback.
- **Revisit plan:** Compute per-row allowed-token bitmasks from the existing GrammarSession in parallel on host threads, upload them with the sampler row metadata, and apply the mask in the native processor/sampler before top-k/top-p/min-p. Verify allowed sets and constrained outputs exactly against the host grammar path on JSON-schema/regex/choice/tool fixtures, and measure JSON throughput at concurrency; keep host fallback for unsupported grammar shapes.
- **hipEngine pointers:** `hipengine/generation/grammar.py:1-7`; `hipengine/generation/grammar.py:274-320`; `docs/reference/SAMPLING.md:78-85`; `docs/reference/SAMPLING.md:285-290`
- **Corpus source:** `~/inference-optimization/techniques/sampling/structured-output-grammar-masks-llguidance.md`

#### serving-system

#### `fast-load-time-weight-repack` — Fast load-time weight packing/repack (batched tiles, cached permutations, LUT bit ops) (P2, confidence: medium)

- **Applies to:** GGUF load-time repack (Qwen4Exp/Qwen35)
- **Why / evidence:** The source's batched-tile/LUT/cached-permutation repack cut TP8 load ~118→30s; hipEngine's load-time repack is host NumPy with per-out-tile Python loops, and a measured Qwen4Exp one-layout pack8 replacement took 979s to load/repack (rejected for numerics too, but the load cost is real). No batched/LUT fast path or GPU repack is registered.
- **Revisit plan:** Profile host repack on one real routed-expert tensor and the full Qwen4Exp T16 window; batch tiles across out_tiles, cache permutations, or move repack to a GPU kernel if host time dominates. Preserve bit-lossless roundtrip and measured memory peak; pitfalls: host RAM peak, sidecar cache reuse, no arithmetic change, validate against unpack oracle.
- **hipEngine pointers:** `hipengine/quant/gguf_q4_k.py`; `hipengine/loading/qwen4_exp_materialize.py`; `docs/QWEN4EXP-T16-RESIDENCY.md`; `docs/campaigns/QWEN3.8-FLASH-NEXT.md`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/fast-load-time-weight-repack.md`

#### `fast-readiness-signaling` — Fast readiness signaling: ready file, HTTP availability, front door from container start (P2, confidence: medium)

- **Applies to:** server startup readiness
- **Why / evidence:** hipEngine's eager startup runs raw warmup plus chat smoke, scratch probe and optional MTP smoke before readiness is set, and uvicorn only listens after lifespan startup; the source removes verification generation from readiness and marks routable as soon as HTTP answers. hipEngine's warmup is needed for graph capture/JIT, but chat smoke and scratch probe may be separable from readiness.
- **Revisit plan:** Measure `last_startup_timings` / `startup_checks` on production models; if chat_smoke/scratch_probe/mtp_smoke add material time after weights are loaded, move non-essential smoke after readiness or run it in background while keeping required graph warmup before serving. Pitfalls: readiness must not advertise a route before its warmup/route decision exists; don't hide startup failures.
- **hipEngine pointers:** `hipengine/server/api.py`; `hipengine/server/readiness.py`; `hipengine/server/__main__.py`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/fast-readiness-signaling.md`

#### speculative

#### `cost-model-per-step-draft-length` — Per-step draft/verify length from acceptance estimate and profiled cost curve (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Qwen4Exp MTP/DFlash, Muse Glimmer DFlash, NemoChonk; framework planner
- **Why / evidence:** The source picks each request's verify length per step by maximizing expected accepted tokens/ms using a per-prefix acceptance estimate plus a profiled step-cost table that includes MoE expert-union cost, ragged packing and per-total-length graph replay; its 2x3090 estimate was revised to +0-5%. hipEngine has AdaptiveDepthController (acceptance-triggered adjacent-depth probes, tokens/ms EWMA), AdaptiveBudgetController (DFlash-vs-AR profit window, currently bench/test) and NemoChonk width-aware depth, but no profiled per-depth cost curve or ragged per-request length optimizer.
- **Revisit plan:** Framework-level mechanism that generalizes across MTP/DFlash providers and the shared planner, not model-specific. First extend AdaptiveDepthController with a monotone per-depth step-cost table (clamp EMA forward costs non-decreasing to avoid the source's unvisited-length trap) plus a per-request acceptance estimate, and evaluate on Qwen4Exp MTP/DFlash and Muse Glimmer DFlash. Gate decisions on timing-driven output-safe target-corrected greedy and measure end-to-end against fixed/adaptive depth; pitfalls: source estimate only +0-5% on 2x3090 and hipEngine already rejected cumulative-probability stop policies on Qwen4-35B-A3B (EXPERIMENTS rows 2026-12-17).
- **hipEngine pointers:** `hipengine/speculative/adaptive_depth.py`; `hipengine/speculative/adaptive_budget.py`; `hipengine/speculative/packing.py`; `hipengine/generation/nemochonk.py`; `benchmarks/EXPERIMENTS.md 2026-12-17 MTP depth rows`
- **Corpus source:** `~/inference-optimization/techniques/speculative/cost-model-per-step-draft-length.md`

#### `draft-kv-in-target-swa-slots` — Store the speculative draft model's KV in the target's sliding-window slots (P2, confidence: high)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer 1.5 DFlash/DFlash2 and Qwen4 DFlash2; DFlash draft KV capacity
- **Why / evidence:** The source stores DFlash2's all-SWA draft KV (5 layers, window 2048) in the target's sliding-window slot pool instead of a full-attention-sized per-token pool, freeing 18.89 GB on GB300 TP4 at unchanged acceptance. hipEngine's Muse Glimmer DFlash runtime allocates full max_context * kv_dim per draft layer while draft attention only reads the sliding window (runtime/muse_glimmer_dflash.py, speculative/dflash2_native.py ctx_k/ctx_v sized max_context_len with sliding_window), so the draft KV pool is oversized or duplicated relative to target SWA state.
- **Revisit plan:** Generalizes to every SWA-layer DFlash/DFlash2 drafter and to the shared DFlash context-cache owner, not one model; the target SWA slot-map part needs a target that exposes SWA pools (Muse Glimmer has window-2048 SWA layers and global NoPE layers). First bound/ring the draft KV to the sliding window (or map it into the target SWA slot pool) on Muse Glimmer DFlash/DFlash2 and prove draft proposals/outputs are unchanged; measure peak device memory at 8K-131K context on gfx1100 and gfx1151. Pitfalls: prefix save/restore and truncation across the ring, draft KV ownership vs target eviction, and gfx1151 unified memory lowers urgency compared with 48 GB gfx1100.
- **hipEngine pointers:** `hipengine/runtime/muse_glimmer_dflash.py`; `hipengine/speculative/dflash2_native.py`; `hipengine/speculative/dflash_context.py`; `hipengine/loading/dflash.py`; `hipengine/generation/muse_glimmer_gguf.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/draft-kv-in-target-swa-slots.md`

#### `fused-sharded-draft-head-topk` — Fused and vocab-sharded draft-head argmax/top-k reduction (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 DFlash2/Muse Glimmer draft head and Qwen4Exp MTP draft head
- **Why / evidence:** The source reduces draft logits to (value, id) pairs inside the draft-head GEMV or per shard (per-CTA argmax for greedy, warp-bitonic top-16 for the selector) so full draft logits are never written, rescanned or gathered; q4x removed a 1.15 MB write/read and Muse's 202k-vocab head+topk fell 1.00->0.676 ms, while 3-rank top-k split on MI50 lost 14.1% acceptance from rounding. hipEngine's DFlash2 native select writes full block_size*vocab logits and then runs dflash2_top16_rows, and Muse Glimmer DFlash computes/copies full logits to host; hipEngine has a fused w8a16_lm_head_argmax_rows_bf16 target head and MTPSubsetHead row cap, but no fused draft-head top-k/argmax path.
- **Revisit plan:** Generalizes across draft-head consumers (DFlash2/Muse Glimmer, Qwen4Exp/GGUF MTP) as a registry kernel/primitive rather than one model; the multi-GPU sharded/LL-word part is not applicable on single-GPU hipEngine. First add a fused draft-head GEMV + argmax/top-16 kernel for the DFlash2/Qwen4Exp MTP draft head, reusing the w8a16_lm_head_argmax_rows_bf16 pattern and selector top-k reduction, and verify exact argmax/top-16 IDs against the full-logit path. Pitfalls: source persistent-CTA variant lost +43us; different rank rounding changed acceptance, so keep a single-GPU reduction order and check selector acceptance parity.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear/lm_head.py`; `hipengine/kernels/hip_gfx1100/speculative/dflash2.py`; `hipengine/speculative/dflash2_native.py`; `hipengine/runtime/muse_glimmer_dflash.py`; `hipengine/runtime/mtp_draft_head.py`; `hipengine/kernels/hip_gfx1100/speculative/mtp_nextn.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/fused-sharded-draft-head-topk.md`

#### `greedy-accept-sync-elimination` — Remove per-step host sync and broadcast of greedy accept results (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer DFlash and Qwen4Exp MTP eager host loops; shared speculative serving layer
- **Why / evidence:** The source defers the host read of accepted lengths so the next draft/verify launches queue before the host needs the result, and skips NCCL broadcast of greedy accepts when all TP ranks compute the same argmax; deferred sync alone damaged 3/1,248 answers at 16 users and only passed inside the next5l build. hipEngine native-cycle routes keep accept/commit device-resident (NATIVE_SPEC_CYCLE.md N2/N3/N4, dflash_accept.hip), but Muse Glimmer DFlash (muse_glimmer_dflash.py np.argmax/truncate) and Qwen4Exp MTP (consume_proposal_rows host loop) still synchronize and decide on the host each cycle; TP broadcast is not applicable on single-GPU hipEngine.
- **Revisit plan:** Framework/serving-layer mechanism that generalizes to every eager host-loop provider (Muse Glimmer DFlash, Qwen4Exp MTP, any future provider), while native-cycle providers already cover it; the TP broadcast-skip part is inherently single-GPU N/A. First move greedy accept/commit for Muse Glimmer DFlash and Qwen4Exp MTP to device-side accept with a deferred D2H read, keeping the next proposal/verify launches queued, and measure cycle wall plus exact output parity. Pitfalls: source's standalone deferred sync changed 3/1,248 answers, so pair with read-once/fused accept and gate output equality across seeds/schedules.
- **hipEngine pointers:** `hipengine/speculative/native_cycle_graph.py`; `hipengine/speculative/native_cycle.py`; `hipengine/kernels/hip_gfx1100/speculative/dflash_accept.hip`; `hipengine/generation/muse_glimmer_dflash.py`; `hipengine/generation/qwen4_exp_mtp_stages.py`; `docs/reference/NATIVE_SPEC_CYCLE.md`
- **Corpus source:** `~/inference-optimization/techniques/speculative/greedy-accept-sync-elimination.md`

#### `on-device-single-graph-spec-accept` — Single-CUDA-graph full speculative step with on-device lossless rejection sampling and KV injection (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer DFlash (sampled) and Qwen4Exp MTP eager cycles; native-cycle ABI
- **Why / evidence:** The source captures the whole speculative cycle (neural draft or lookup, 8-row verify, on-device greedy/Leviathan rejection sampling keyed by a device step counter, and drafter KV injection) in one CUDA graph with zero host round-trips, lifting sampled T=0.6-1.0 decode from ~131 to 239-254 tok/s (1.83x). hipEngine has native target+accept graph submission (speculative/native_cycle_graph.py), device sampled-accept kernels (kernels/hip_gfx1100/speculative/sampled_accept.hip used by GGUF MTP2/MoE), and N3P proposal graphs separately, but Muse Glimmer DFlash and Qwen4Exp MTP still host-loop proposal/accept and there is no single combined draft+verify+accept+KV-inject graph.
- **Revisit plan:** Framework-level mechanism that generalizes to any provider with device-side draft/accept support; Muse Glimmer DFlash's sampled path is currently unimplemented (greedy_only), so it is also the natural first sampled provider. First build a single HIP graph for one eager host-loop route (Muse Glimmer DFlash or Qwen4Exp MTP) with a device state buffer (position, accept count, step counter, PRNG) and on-device accept/KV injection, then verify greedy IDs and sampled distribution equality against the host loop. Pitfalls: hipEngine rejected Qwen4-35B-A3B draft-graph extensions (EXPERIMENTS 2026-12-17) and N3P/N4 separate graphs did not beat the direct graph on W7900 (NATIVE_SPEC_CYCLE.md), so profile host-roundtrip savings before committing.
- **hipEngine pointers:** `hipengine/speculative/native_cycle_graph.py`; `hipengine/speculative/native_cycle.py`; `hipengine/kernels/hip_gfx1100/speculative/sampled_accept.hip`; `hipengine/generation/mtp_sampled_accept.py`; `hipengine/generation/muse_glimmer_dflash.py`; `hipengine/generation/qwen4_exp_mtp.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/on-device-single-graph-spec-accept.md`

#### `suffix-automaton-shadow-view-drafting` — Suffix-automaton drafting over JSON-escaped and diff shadow views (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Qwen4-35B-A3B and Muse Glimmer 1.5 agentic edit workloads
- **Why / evidence:** The source matches the generated suffix against linear-time suffix automata of the prompt plus JSON-escaped and diff-prefixed shadow tokenizations, adds a numeric-progression drafter, and verifies confident long matches in wide M<=64 blocks (agentic edits 917-1038 tok/s on 2x3090 Qwen4-35B-A3B, but wide verify regressed 327->184 tok/s until gated on match confidence). hipEngine has request-local PromptLookup (3-token key, max match 64) and NgramMod, but no suffix automaton, JSON/diff shadow views, numeric-progression drafter or wide verify >8.
- **Revisit plan:** Applicable to Qwen4Exp/Muse Glimmer agentic edit workloads and generalizable as a draft-provider/policy feature; the shadow-view tokenizers are workload-specific but model-agnostic. First add JSON-escaped and +/- diff shadow tokenization to PromptLookup and measure hit/acceptance on Qwen4Exp/Muse Glimmer agentic edit workloads; only then add a suffix automaton, numeric progression and confidence-gated wide verify (>8 rows). Pitfalls: ungated wide verify regressed in source, hipEngine's current verify widths are small, and cross-request state must stay out unless explicitly scoped (see cross-request-suffix-decoding).
- **hipEngine pointers:** `hipengine/speculative/prompt_lookup.py`; `hipengine/speculative/ngram_mod.py`; `hipengine/generation/qwen4_exp_mtp.py`; `hipengine/generation/qwen4_exp_serving_mixed.py`; `hipengine/generation/muse_glimmer_dflash.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/suffix-automaton-shadow-view-drafting.md`

#### `token-tree-verification` — Token-tree verification over drafter top-k (DDTree) (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer 1.5 DFlash2 / Qwen4 DFlash2 at c=1; shared tree verifier
- **Why / evidence:** The source builds a best-first tree from a block drafter's per-position top-k, verifies all nodes in one pass with an ancestor-only mask and depth positions, and compacts the deepest matching path; on 8x H200 it raised Muse's official score from 2.679x to 2.739x (+2.23%) at 1 user while every 2+ request tree attempt was killed. hipEngine has generic tree metadata/compilation (speculative/generic.py, TargetVerifyBatch verify_tree) and PARO verify_tree_bulk_and_commit (one request, capture width 0 persistent proposer), but DFlash/Muse Glimmer providers advertise tree_supported False and DFlash verify-graph buckets only support verify_chain (speculative/verify_graph.py).
- **Revisit plan:** Framework/tree-verifier mechanism that generalizes to DFlash2/Muse Glimmer/Qwen4 and any top-k drafter; the source's 1-user-only gain and 2+ request kills make it a c=1 single-request policy, not a general serving default. First generate a top-k DDTree from the DFlash2 selector's top-16 candidates and wire tree verify through the existing tree compiler/PARO ancestor-mask path for Muse Glimmer DFlash2 (single request), with graph bucket support for verify_tree; gate on exact target-corrected greedy output and measure 1-user throughput. Pitfalls: ancestor mask/KV compaction, DFlash verify_graph currently rejects verify_tree, and trees must stay off at 2+ requests per source evidence.
- **hipEngine pointers:** `hipengine/speculative/generic.py`; `hipengine/speculative/interfaces.py`; `hipengine/speculative/verify_graph.py`; `hipengine/runtime/qwen35_paro_runner.py`; `hipengine/generation/muse_glimmer_dflash.py`; `docs/reference/DFLASH.md`
- **Corpus source:** `~/inference-optimization/techniques/speculative/token-tree-verification.md`

#### `verify-block-length-at-tile-stairs` — Pick the verify block length at the kernels' tile stairs (16 and 21 query tokens), and budget its graph memory (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Qwen4Exp DFlash2/NextN, Muse Glimmer DFlash, NemoChonk MTP
- **Why / evidence:** The source shows verify step cost rises in stairs at kernel tile boundaries (GPTQ-Marlin 16-row M tile, HyperQwen 128-row attention tile with G=6 -> 22nd token re-reads KV), making 16 and 21 sensible block lengths and making larger graph memory compete with the pinned KV pool. hipEngine has analogous cliffs: DFLASH rowtile admission `_PACK8_ROWTILE_MAX_ROWS = 4`, W8 rowtile 2/3/4 templates (EXPERIMENTS 2026-12-19), DFlash chain graph buckets 2/4/8 (speculative/verify_graph.py), and NextN verify rows 2-8, but no stair-aware verify-width selection policy.
- **Revisit plan:** Generalizes to all block/chain verify providers and the shared graph-bucket/planner layer; NemoChonk's width-aware depth policy is a precedent, while the specific tile sizes are kernel/quant-specific. First measure per-width verify step ms on Qwen4Exp DFlash2/NextN and Muse Glimmer DFlash (widths 2..16) to locate tile cliffs, then choose candidate depths at the stairs and budget graph memory separately from the KV pool. Pitfalls: graph memory can starve the KV pool, wider blocks can lower acceptance, and tile boundaries differ by quant/kernel so the policy must derive from kernel capabilities rather than model identity.
- **hipEngine pointers:** `hipengine/speculative/verify_graph.py`; `docs/reference/DFLASH.md`; `hipengine/kernels/hip_gfx1100/speculative/mtp_nextn.py`; `hipengine/generation/nemochonk.py`; `benchmarks/EXPERIMENTS.md 2026-12-19 NemoChonk MTP target verification row`; `benchmarks/EXPERIMENTS.md 2026-12-19 NemoChonk adaptive MTP policy row`
- **Corpus source:** `~/inference-optimization/techniques/speculative/verify-block-length-at-tile-stairs.md`

#### `verify-rows-in-weight-bound-regime` — Spend spare weight-bound step capacity on verify rows (P2, confidence: medium)

- **Applies to:** gfx1100/gfx1151 concurrent serving (Qwen4Exp, NemoChonk, GGUF/PARO) and shared packing planner
- **Why / evidence:** The source spends the flat weight-bound region of a decode step on verify rows and prefill chunks, stopping before GEMMs become compute-bound (about 96 rows on RTX 5090, 256 on H100; H100 3 drafts 32 in flight 2,574->3,418 tok/s, V100 8 sessions code 28.9->82.6 tok/s per session). hipEngine has SpeculativePackingBudget with max_verify_rows_per_round (speculative/packing.py) and concurrency C2/C4/C8, but no production per-arch flat-region row cap; policy.py's P9 concurrency cells currently select k=0 for Qwen3.8 and the packing budget has no production consumer.
- **Revisit plan:** Framework-level mechanism that generalizes across models/quant providers and the shared packing/planner layer, with per-arch/per-kernel row caps (gfx1151 vs gfx1100, MoE expert-union cost). First measure decode step ms vs total rows on gfx1151/gfx1100 for Qwen4Exp, NemoChonk and GGUF targets to find each flat region, then wire a capability/shape-based row cap into speculative packing/planning so concurrent requests can spend spare rows on verify; re-measure at c=1..8. Pitfalls: source's 128-row point was 6% slower than plain decode, MoE expert-union cost moves the cliff earlier, and output ownership/rollback must stay per request.
- **hipEngine pointers:** `hipengine/speculative/packing.py`; `hipengine/speculative/policy.py`; `hipengine/speculative/frontier.py`; `docs/reference/CONCURRENCY2.md`; `docs/reference/EXTERNAL-MTP-BATCHING.md`
- **Corpus source:** `~/inference-optimization/techniques/speculative/verify-rows-in-weight-bound-regime.md`

### 4.3 P3 candidates

#### attention-kernels

#### `attention-prologue-load-hoisting` — One-pass attention prologue: issue every sequence-independent load at kernel entry (P3, confidence: medium)

- **Applies to:** batch-1 decode/verify attention latency (Muse, Gemma4, Qwen4Exp QSA, paged decode); gfx11
- **Why / evidence:** The mechanism is a one-pass attention prologue that hoists sequence-independent loads (Q/K/V rows, positions, RoPE tables, scales), does QK-norm in registers, and overlaps page-table/sequence-length loads instead of paying a chain of dependent global trips. hipEngine already has pieces (Muse fuses QK-norm/RoPE/KV append; paged_attn_decode precomputes token offsets/shared block tables), but decode attention and QK-norm/RoPE/KV append remain separate launches in several paths, so prologue load latency is not fully hidden.
- **Revisit plan:** Profile batch-1 decode/verify dependent loads and launch gaps on Muse/Gemma4/Qwen4Exp QSA/paged decode; test fusing QK-norm+RoPE+KV append into the attention launch (or hoisting sequence-independent loads and page-table reads to kernel entry) while preserving exact arithmetic. First step: measure the separate-launch/global-trip cost in a decode graph, then prototype one fused prologue kernel for Muse or QSA. Gate bit-exact logits/IDs and decode latency; pitfall graph replay hides launch cost, so measure device-side loads, not only host dispatch.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip`; `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/attention-prologue-load-hoisting.md`

#### `indexer-block-scorer-queries-in-registers` — Indexer block scorer with verify-window queries held in registers (P3, confidence: medium)

- **Applies to:** Qwen4Exp QSA indexer scoring for decode/MTP verify windows; gfx11
- **Why / evidence:** The technique keeps the 1-4 verify-window queries in registers across the block-scoring loop and reduces indexer-head products with a short shuffle scatter, staying bitwise identical. hipEngine's QSA index scorer has a prefill tiled/rows kernel (queries staged once in LDS and key blocks walked) and a parent one-warp-per-(query,block) kernel for small query counts; it does not have a register-resident verify-window scorer or the 6-shuffle scatter, so small-row decode/MTP scoring still reloads query data per block/uses the longer head-reduction tree.
- **Revisit plan:** Measure the QSA indexer score share for 1-4 query verify windows at 4K-64K context; if material, add a register-resident scorer for 1-4 queries that keeps each query slice in registers across blocks and reduces indexer heads with a shorter shuffle scatter, bitwise identical to the parent. First step: a standalone operator test comparing outputs and timing against `qwen4_exp_qsa_score_f32` on 1/2/4 queries. Gate bitwise equality and decode/MTP verify latency; keep the existing tiled/rows kernels as fallback and watch VGPR pressure.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.py`; `hipengine/runtime/qwen4_exp_runner.py`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/indexer-block-scorer-queries-in-registers.md`

#### `int8-qk-sageattention-prefill` — SageAttention-style INT8 QK prefill attention (P3, confidence: medium)

- **Applies to:** long-context prefill attention on gfx11 (Qwen4Exp/Qwen3.8); INT8 WMMA
- **Why / evidence:** SageAttention-style prefill runs QK^T on INT8 tensor cores with per-row Q scales and per-head channel-mean K smoothing (softmax-invariant), keeping P.V in BF16. hipEngine prefill attention currently uses F16/BF16 WMMA with FP32 scores (flash_prefill_wmma, QSA WMMA), not INT8 QK; gfx11 has INT8 WMMA, so the mechanism is portable but quality/rate tradeoffs are unproven on RDNA3 (the brief lists INT8 WMMA at the same headline TFLOP/s class as FP16/BF16, so the gain may be small).
- **Revisit plan:** Screen INT8 QK prefill with per-row Q scales and per-head K channel-mean smoothing on Qwen4Exp/Qwen3.8 long-context prefill, keeping P.V in BF16 and F16/BF16 as fallback. First step: measure prefill attention share at 4K-64K and test an operator-level INT8-QK/FP32-softmax kernel against FP16 on gfx11, including teacher KL/top-1. Pitfalls: gfx11 INT8 WMMA may not beat F16 if attention is bandwidth/LDS bound; block-selection/indexer effects must be gated, and only promote on end-to-end prefill A/B.
- **hipEngine pointers:** `docs/KERNELS.md`; `docs/reference/ROOFLINE-gfx1151.md`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa_wmma.hip`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/int8-qk-sageattention-prefill.md`

#### `interior-tile-mask-elision` — Interior-tile classification and bounds-form masking (P3, confidence: medium)

- **Applies to:** causal/sparse prefill attention mask optimization; gfx11 (dense_flash_prefill, QSA WMMA, flash_prefill_wmma)
- **Why / evidence:** The technique replaces materialized masks with [lo, hi] bounds, classifies interior tiles as unmasked, runs them without mask checks/reads and handles the masked diagonal last. hipEngine's dense_flash_prefill already bounds key_end and skips materialized keep_mask reads when causal, but its inner loop still tests `kk < row_limit` and optional mask per key; QSA WMMA reads a selection mask per query/tile. There is no explicit interior-tile fast path, so per-key mask/branch work remains in hot tiles.
- **Revisit plan:** Add an interior-tile classification to dense_flash_prefill/QSA WMMA/flash_prefill_wmma: compute each query block's valid key range, run fully unmasked interior key tiles with no mask reads or per-key bounds branches, then handle the masked diagonal/window edge. First step: implement for dense_flash_prefill (causal null mask) and verify bitwise output plus timing on 1K-8K prompts. Gate exactness/quality and prefill latency; pitfall on gfx11 may be memory-bound, so keep only if paired prefill improves.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/dense_flash_prefill.hip`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa_wmma.hip`; `hipengine/kernels/hip_gfx1100/attention/flash_prefill_wmma.hip`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/interior-tile-mask-elision.md`

#### `one-round-parallel-split-merge` — One-round split merge with all partial loads issued together (P3, confidence: medium)

- **Applies to:** split-KV merge latency in Muse combine and paged split reduce; gfx11
- **Why / evidence:** The technique issues every split's O, m and l loads as one batch of independent loads (clamped indices so the compiler hoists them), then performs the reduction in order, cutting dependent L2 round trips. hipEngine's Muse combine and paged split reduce kernels cooperatively load m/l into LDS but then loop over splits accumulating `partial_out[s]` sequentially per output dimension, which leaves a dependent load/accumulate chain; batching those loads while preserving accumulation order is exact and portable.
- **Revisit plan:** Profile split-merge latency in Muse combine and paged split-K reduce at long context; if merge time is visible, unroll/batch the split loads (clamped indices, all m/l/O loads issued together) while summing in the original split order, and keep gate fusion. First step: microbench the existing combine/reduce vs a batched-load variant on the same partial buffers. Gate bit-exact outputs and merge latency; watch register/LDS pressure at large split counts and keep a fallback for huge split counts.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/muse_glimmer_decode_attention.hip`; `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/one-round-parallel-split-merge.md`

#### `sparse-indexer-reuse-across-draft-steps` — Reuse sparse-attention indexer selections across MTP draft steps (P3, confidence: medium)

- **Applies to:** Qwen4Exp QSA MTP draft/verify chain; gfx11
- **Why / evidence:** The technique keeps the first sparse block selection during an MTP draft chain and appends each newly drafted position instead of recomputing indexer selection for every draft step. hipEngine's Qwen4Exp QSA index state has metadata reuse after append and rollback tokens, and its MTP draft layer is a c1 H256 QSA path, but the draft loop does not appear to cache/extend a block selection across consecutive draft steps; each sparse step selects from its updated positions.
- **Revisit plan:** Measure QSA indexer score+top-k cost inside the Qwen4Exp MTP draft loop; if it is material, keep the first draft row's selected block set and extend it with each new drafted position's block (invalidating on prompt/prefix reset), while target verify remains exact. First step: add a draft-chain diagnostic counting selection launches/time per accepted token. Gate draft acceptance rate, target exact logits, and cycle time; pitfall selection must include the new position's own block and stale cached selections across requests are a correctness hazard.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_mtp.py`; `hipengine/runtime/qwen4_exp_batch_qsa_index.py`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/sparse-indexer-reuse-across-draft-steps.md`

#### `stream-k-flat-key-partition` — Stream-K / LeanAttention flat equal-work key partition across the batch (P3, confidence: low)

- **Applies to:** mixed-length batched decode/verify full-attention layers; gfx11
- **Why / evidence:** The technique lays all requests' keys end to end and gives each CTA of one persistent wave an equal share (charging virtual keys at request boundaries), then merges partials per request so a batch does not wait for its longest request. hipEngine's batch decode uses row-batched split-K with a common split count derived from max context and per-row valid_splits; there is no flat stream-K equal-work partition across the batch, so heterogeneous-length batches can still have per-row work imbalance.
- **Revisit plan:** First profile mixed-length batch decode (e.g., c4/c8 with 512 vs 8K contexts) to see whether wave-tail/load imbalance is material; if so, prototype a flat equal-work key partition across rows with per-request partial merge and virtual-key overhead charging. Gate exact/quality output and batch decode latency; pitfalls: changes split boundaries/arithmetic (ordered reduction contracts), complicates graph capture and KVLiveSpans per-row bounds, and may not pay when lengths are similar or occupancy already saturates.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`; `hipengine/runtime/qwen35_gguf_full_attention_decode_batch.py`; `hipengine/dispatch/kv.py`
- **Corpus source:** `~/inference-optimization/techniques/attention-kernels/stream-k-flat-key-partition.md`

#### gemm-gemv

#### `coded-weight-exception-correction` — Handling 12-bit code exceptions: in-fragment patching vs fixer warps vs epilogue (P3, confidence: low)

- **Applies to:** companion to lossless 12-bit coded BF16 GEMV; all BF16 dense models
- **Why / evidence:** Source shows in-fragment trailer patching beats epilogue gathers, fixer warps and accumulator folding by 4-11 us at m128 while preserving exactness; hipEngine has no coded-weight codec yet. It has standalone value only as the correction mechanism for lossless-12bit-coded-bf16-gemv.
- **Revisit plan:** Only pursue if lossless-12bit-coded-bf16-gemv clears CPU codec simulation. First implement per-(w_block, split, warp) exception lists and an in-register trailer patch, not epilogue gathers/fixer warps; verify exactness at 0.05% and 0.2% injected exception densities and across two graph replays. Generalizes to any lossless coded BF16 weight format across model families (not model-specific), but has no standalone value without the codec.
- **hipEngine pointers:** `docs/KERNELS.md 149,209`; `docs/reference/ROOFLINE-gfx1151.md`; `docs/ROOFLINE.md §11`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/coded-weight-exception-correction.md`

#### `in-gemm-last-cta-split-k-reduce` — In-GEMM split-K reduce by the last-arriving CTA with a self-resetting counter (P3, confidence: medium)

- **Applies to:** small-N dense/selected GEMM split-K combine on gfx11; all model families
- **Why / evidence:** Source removes separate split-K reduce/memset nodes and keeps graph replay safe with a last-CTA counter and fixed-order combine; hipEngine has attention split-K reduce and graph replay but no GEMM split-K combine. gfx11 lacks clusters/DSMEM, so release/acquire global atomics plus a self-resetting counter or split-0 zeroing is the portable design.
- **Revisit plan:** Treat as the combine design for decode-gemv-split-k-sizing: per-tile counter plus fixed-order partial sum, split-0 zeroing/flag or self-resetting counter, verify two back-to-back graph replays, determinism and no shared-memory float atomics; prototype on router/GDN a/b/draft projections. Generalizes as a framework-level split-K combine across any small-N dense/selected GEMM and model family, not model-specific; currently hipEngine only has separate-reduce attention split-K.
- **hipEngine pointers:** `docs/KERNELS.md 184,390,416,445`; `docs/reference/ROOFLINE-gfx1151.md §7`; `hipengine/runtime/`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/in-gemm-last-cta-split-k-reduce.md`

#### `interleaved-small-batch-mmvq-per-arch-tables` — Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables (P3, confidence: medium)

- **Applies to:** gfx1151/gfx1100 2-8 token GGUF decode/verify across quant formats
- **Why / evidence:** Source uses interleaved q8_1 activations plus a per-arch/format/token/row-class rows-per-warp table, bitwise identical to the plain kernel, and measured 899->491 us on a Q5_K head at 5 tokens; hipEngine has Q8_1 packing and multi-row kernels but no interleaved activation layout or measured table. It is portable to gfx11 dp4a, though the source data is sm120.
- **Revisit plan:** Profile activation-load share in 2-8 token GGUF decode/verify on gfx1151/gfx1100; prototype an interleaved Q8_1 activation layout plus rows-per-warp choices for Q4_K/Q5_K/Q6_K/Q8_0, preserving bitwise identity and using a per-arch/format/token/row-class table with a 3% threshold and interleaved decode A/B. Generalizes across quant formats and model families via the Q8_1 activation producer and dispatch, not model-specific; no table has been measured on gfx11 yet.
- **hipEngine pointers:** `docs/KERNELS.md 169,245-247,289,331,337`; `hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip`; `hipengine/kernels/hip_gfx1151/hy4_expert_i8.hip`; `docs/reference/ROOFLINE-gfx1151.md §6.4`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/interleaved-small-batch-mmvq-per-arch-tables.md`

#### `lossless-12bit-coded-bf16-gemv` — Lossless 12-bit coded BF16 weights streamed through weight-bound GEMVs (P3, confidence: low)

- **Applies to:** weight-byte-bound BF16 dense decode (Dense Llama, NemoChonk dense, BF16 vision/audio)
- **Why / evidence:** Source cuts BF16 weight bytes 25% at m<=32 with exactness, but loses at m>=128 and was superseded in serving because prefill/verify fallbacks need BF16 expansion; hipEngine supports BF16 dense models and c=1 decode is bandwidth-bound, with no lossless codec. High potential but high complexity and source serving negative result.
- **Revisit plan:** First run CPU codec simulation on hipEngine BF16 checkpoints (exception rate, byte savings, load/repack time, memory cost); only build the kernel if exception rate is low and prefill/m>=128 can keep BF16 fallback or cheap expansion. Use per-warp global/LDS loads (no TMA/mbarrier on gfx11) and in-register exception trailer; exactness gate. Generalizes to any BF16 dense projection/model family (Dense Llama, NemoChonk dense, BF16 vision/audio), not model-specific, but is inherently limited to weight-byte-bound small-m and must not regress prefill.
- **hipEngine pointers:** `docs/KERNELS.md 149,209`; `docs/reference/ROOFLINE-gfx1151.md`; `docs/ROOFLINE.md §11`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/lossless-12bit-coded-bf16-gemv.md`

#### `pad-m-to-dodge-cublas-cliff` — Pad tiny-M GEMMs to dodge a cuBLAS kernel-selection cliff (P3, confidence: medium)

- **Applies to:** hipBLASLt/rocBLAS tiny-M library routes on gfx1100/gfx1151 (Yue2, Laguna, Hy4, vision, GGUF F16)
- **Why / evidence:** Source found a 5x cuBLAS heuristic cliff at M=2..4 on a skinny BF16 GDN projection and fixed it by zero-padding to M=5; ROCm heuristics can have analogous M-cliffs, while hipEngine mostly uses custom GEMV but still routes library-backed projections. Padding changes the selected kernel and rounding, so algorithm pinning is preferable if a cliff exists.
- **Revisit plan:** Sweep M=1..draft+1 with graph replay on production hipBLASLt/rocBLAS-backed projections on gfx1151/gfx1100; if a cliff exists prefer offline algorithm pin/override table over padding, and gate output parity/batch invariance because padding can alter BF16 rounding. Generalizes framework-wide to all library-backed routes across model families (Yue2, Laguna, Hy4, vision, GGUF F16), not model-specific; the source cliff is sm86/cuBLAS-specific.
- **hipEngine pointers:** `hipengine/core/hipblaslt.py`; `hipengine/core/rocblas.py`; `scripts/hipblaslt_algo_scan.py`; `docs/reference/ROCM-AI.md`; `docs/KERNELS.md 176,458`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/pad-m-to-dodge-cublas-cliff.md`

#### `pretransposed-nn-weight-layout-cublas` — Pretransposed NN weight layout for cuBLASLt plans (P3, confidence: medium)

- **Applies to:** all library-backed dense projections on gfx1100/gfx1151; per-shape experiment
- **Why / evidence:** Source won narrowly on one m256 o-projection (9.456->9.040 us) but lost slightly on prefill and on the FP32 pooler/router, so it is a per-shape library-layout experiment; hipEngine stores row-major weights and calls hipBLASLt/rocBLAS, where TN/NN kernel families can also differ. Extra twin memory is a real cost.
- **Revisit plan:** Test a transposed contiguous NN weight layout on a shortlist of library-backed projection shapes (Yue2/Laguna/Hy4/GGUF Q6 F16) with pinned algorithm and cold-L2 graph replay, accounting for twin memory and dropping the original if possible; not a rule. Generalizes to all library-backed projections across model families, not model-specific, but only worth it per shape where the library picks a better kernel family.
- **hipEngine pointers:** `hipengine/core/hipblaslt.py`; `hipengine/core/rocblas.py`; `scripts/hipblaslt_algo_scan.py`; `docs/reference/ROCM-AI.md`; `docs/KERNELS.md 176,458`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/pretransposed-nn-weight-layout-cublas.md`

#### `stream-k-and-tile-stealing` — Stream-K and tile-stealing load balancing for GEMM/GEMV tails (P3, confidence: low)

- **Applies to:** gfx1151/gfx1100 mid-M prefill GEMM tails (Qwen4Exp/Qwen3 dense, Hy4, Ornith)
- **Why / evidence:** Source wins at M=512-2048 on RTX 5090 by removing wave-quantization/slow-SM tails but loses at decode and on H200; hipEngine gfx11 WMMA prefill has tail risk on 40/96 CUs and no stream-K/tile-stealing. The fix-up cost must be measured against the tail first.
- **Revisit plan:** Instrument per-CTA finish spread/tail on production gfx11 prefill GEMMs (Qwen4Exp/Qwen3 dense, Hy4, Ornith) with timestamps; only build stream-K/epoch-flag fix-up or static+atomic tail stealing if the tail exceeds fix-up cost, use fixed-order reduce and avoid decode/m<128. Generalizes across dense/selected prefill GEMMs and model families, not model-specific; currently no stream-K in hipEngine.
- **hipEngine pointers:** `docs/reference/ROOFLINE-gfx1151.md §7,§8`; `docs/KERNELS.md 171-173,329`; `docs/ROOFLINE.md §7`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/stream-k-and-tile-stealing.md`

#### `two-rows-per-wave-drafter-body-gemv` — Two weight rows per wave in a small-batch drafter-body GEMV, dispatched per quant format (P3, confidence: medium)

- **Applies to:** gfx1151/gfx1100 block-drafter body GEMVs at T<=4 (Muse Glimmer DFlash2, Qwen4 NextN, Qwen3.8 Flash-Next MTP, Laguna DFlash)
- **Why / evidence:** Source shows halving rows per wave cut VGPR (155->83 Q4_K, 127->84 Q6_K), doubled blocks and cut drafter body time 15.2% bit-exactly; per-format dispatch and deeper unroll lost. hipEngine has model-specific drafter/selected Q4_K/Q6_K kernels where rows-per-wave/occupancy tradeoffs may not be swept on gfx11.
- **Revisit plan:** Profile drafter-body projections at T<=4 on gfx1151/gfx1100 (Muse Glimmer DFlash2, Qwen4 NextN, Qwen3.8 Flash-Next MTP, Laguna DFlash) for VGPR/occupancy and grid blocks; test rows-per-wave 2 vs 4 with a flat schedule (per-format batching lost in source) and measure draft round plus acceptance, not just body. Generalizes across block-drafter model families and selected Q4_K/Q6_K kernels, not model-specific; current drafter body kernels are model-specific.
- **hipEngine pointers:** `docs/KERNELS.md 245-247,318,331,424`; `hipengine/kernels/hip_gfx1100/speculative/dflash_drafter.hip`; `docs/reference/DRAFTER_DENSE_ROOFLINE.md`
- **Corpus source:** `~/inference-optimization/techniques/gemm-gemv/two-rows-per-wave-drafter-body-gemv.md`

#### kv-cache

#### `nvfp4-qat-matched-kv-cache` — NVFP4 (E2M1 block-16 + scale) KV cache matched to the model's KV QAT (P3, confidence: medium)

- **Applies to:** Qwen4/Qwen3.8 long-context capacity mode; gfx11 has no native FP4 tensor cores but can decode E2M1 in integer ALU
- **Why / evidence:** hipEngine has NVFP4 weight projections for Inkling but no NVFP4 KV codec; Qwen4Exp/QSA KV is BF16-only and dense Qwen INT8 KV is the current capacity route. The technique is a Qwen4 QAT-matched E2M1 block-16 KV format that fits ~1M tokens in ~6.7 GB but measured higher KL than INT8 KV, so it is a long-context opt-in rather than a default. It is a plausible capacity candidate if 1M-token serving becomes a target.
- **Revisit plan:** If long-context (hundreds of K to 1M) Qwen4 serving becomes a target, add a packed E2M1 block-16 KV codec with one scale per 16 elements and an in-kernel dequant path for QSA/dense attention; first run a quality screen against INT8 and BF16 (teacher KL/top-1, long-context retrieval) and a gfx11 microbench of integer E2M1 decode vs BF16/INT8. Pitfalls: no FP4 hardware on gfx11, extra dequant ALU may make decode slower than INT8; keep INT8/BF16 as fallback and do not change the default without model-quality evidence.
- **hipEngine pointers:** `docs/reference/KVCACHE.md`; `hipengine/kvcache/policy.py`; `hipengine/runtime/qwen4_exp_batch_state.py`
- **Corpus source:** `~/inference-optimization/techniques/kv-cache/nvfp4-qat-matched-kv-cache.md`

#### `prompt-boundary-checkpoints-exact-retry` — Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse (P3, confidence: high)

- **Applies to:** Qwen4Exp/Qwen35/NemoChonk prefix-cache checkpoints for agentic turns and retries
- **Why / evidence:** hipEngine already captures near-tail and divergence checkpoints and grid points (Qwen4ExpPrefixCache capture_targets, divergence targets in serving_prefix) and restores them for prefix reuse, but it does not capture a root/system-prompt checkpoint at the first block boundary and does not cache final logits for an exact retry; a shared system prompt or identical retry can therefore still recompute at least one chunk or the shared root.
- **Revisit plan:** Extend capture_targets/serving-prefix capture to keep a root checkpoint at the first block-aligned boundary (and optionally a turn-boundary checkpoint), plus a bounded exact-prompt final-logits cache keyed by the snapshot/prompt identity so an exact retry prefills zero tokens. First test multi-session system-prompt reuse and identical retry; gate exact logits, snapshot budget/eviction, and no hit on differing prompts. Pitfall: only block-aligned/validated boundaries are restorable and logits must be evicted/invalidated with the snapshot.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_prefix_cache.py`; `hipengine/generation/qwen4_exp_serving_prefix.py`; `hipengine/runtime/qwen35_gguf_prefix_state.py`; `hipengine/generation/nemochonk.py`
- **Corpus source:** `~/inference-optimization/techniques/kv-cache/prompt-boundary-checkpoints-exact-retry.md`

#### `protected-lru-prefix-cache-segment` — Protected LRU segment for prefix-cache retention (P3, confidence: medium)

- **Applies to:** prefix-cache eviction policy for shared system prompts/hot checkpoints; Qwen4Exp/Qwen35/NemoChonk
- **Why / evidence:** hipEngine's prefix caches use plain LRU by last-use/access with refcounts/pinning for live owners, but there is no protected segment keyed by cross-request sharing/hit frequency; a stream of one-off prompt tails can evict a hot shared system-prompt checkpoint. The technique caps a protected LRU segment at half of byte and entry budgets and evicts unprotected entries first.
- **Revisit plan:** If prefix-cache telemetry shows hot shared-prompt eviction, add a protected LRU segment to Qwen4ExpPrefixCache (and/or BackendRadixCache) based on cross-request hit/sharing counts, capped at 50% of byte and entry budgets, evicting unprotected entries first. First step: instrument snapshot hit counts/reuse and add a unit test where one-off prompts cannot evict a shared checkpoint. Gate repeated-batch first-token latency and ensure stale protected entries cannot permanently consume the budget.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_prefix_cache.py`; `hipengine/kvcache/radix.py`; `hipengine/kvcache/backend_prefix.py`; `hipengine/kvcache/tiering.py`
- **Corpus source:** `~/inference-optimization/techniques/kv-cache/protected-lru-prefix-cache-segment.md`

#### `radix-tree-partial-prefix-eviction` — Partial tail eviction of long cached prefixes in the radix tree (P3, confidence: medium)

- **Applies to:** long-conversation prefix retention under memory pressure; BackendRadixCache/RadixCache
- **Why / evidence:** hipEngine's RadixCache/BackendRadixCache evicts a whole cached snapshot/entry (release all its page_ids and radix node ownership) rather than splitting a page-aligned suffix off a long leaf; Qwen4Exp checkpoints at multiple depths mitigate this for its own cache, but the block radix path has no partial tail eviction. The technique frees only a page-aligned suffix so most of a long conversation remains cached when the allocator needs a small amount of memory.
- **Revisit plan:** Instrument eviction waste on long cached leaves; if a small shortfall evicts a much longer conversation, add page-aligned suffix splitting to BackendRadixCache/RadixCache so eviction releases only the tail pages and rewrites the entry boundary. First test: a shortfall smaller than a leaf frees only the suffix and the remaining prefix still matches. Gate allocator conservation/refcounts, tenant/global quotas, and no extra page leaks.
- **hipEngine pointers:** `hipengine/kvcache/radix.py`; `hipengine/kvcache/backend_prefix.py`; `hipengine/kvcache/pool.py`
- **Corpus source:** `~/inference-optimization/techniques/kv-cache/radix-tree-partial-prefix-eviction.md`

#### launch-fusion

#### `cooperative-single-launch-draft-steps` — Single cooperative launch for all draft steps with atomic cross-SM argmax (P3, confidence: low)

- **Applies to:** Inkling DSpark / Qwen4 draft walk on gfx1100/gfx1151
- **Why / evidence:** One persistent/cooperative launch over all draft steps with device-side atomic argmax cut a DSpark walk 712→62 us and a speculative round +13.2% on H100; hipEngine has a resident DSpark draft chain with graph replay but still launches per-step draft kernels (`inkling2_mini_dspark.py`, `gguf_native_spec_cycle.py`). The H100 TMA/wgmma parts are not portable, leaving only the single-launch walk/argmax mechanism as a candidate.
- **Revisit plan:** Profile Inkling DSpark draft-walk launches and host gaps on W7900/gfx1151; if the walk is >10% of a speculative cycle, prototype one persistent grid (or HIP cooperative launch) that keeps the Markov table on chip and emits argmax via packed 64-bit atomic max. Preserve exact proposals/acceptance and graph capture; pitfalls: 64-bit atomic max support, grid residency, no host readback, quality/acceptance gate.
- **hipEngine pointers:** `hipengine/runtime/inkling2_mini_dspark.py`; `hipengine/runtime/gguf_native_spec_cycle.py`; `hipengine/runtime/inkling2_dspark_gguf.py`
- **Corpus source:** `~/inference-optimization/techniques/launch-fusion/cooperative-single-launch-draft-steps.md`

#### `deferred-rmsnorm-into-consumer-gemm` — Deferred RMSNorm folded into the consumer GEMM (FlashNorm-style) (P3, confidence: low)

- **Applies to:** RMSNorm + projection boundary on gfx1151/gfx1100
- **Why / evidence:** The source closed the epilogue-fold and hot-loop pre-norm variants on H200/3090, and hipEngine already fuses residual+norm and norm+cast; it has no deferred-norm consumer GEMM, so only a profile-driven revisit is justified if a hot projection still pays a standalone norm.
- **Revisit plan:** Price standalone RMSNorm launches on the current production profile (gfx1151 Qwen4Exp / W7900); only if norm is a measurable serial bottleneck, prototype consumer-epilogue rstd scaling while preserving per-row reduction and the quality gate. Source evidence is negative, so the first step is profiling, not a kernel.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/norm/rmsnorm.py`; `docs/KERNELS.md`; `benchmarks/HISTORY.md`
- **Corpus source:** `~/inference-optimization/techniques/launch-fusion/deferred-rmsnorm-into-consumer-gemm.md`

#### linear-attention-ssm

#### `fused-deltanet-gdp-conv-recurrence-norm-megakernel` — Layer-wise fused DeltaNet/GDP conv1d, decay/beta, recurrence, and gated RMSNorm megakernel (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Qwen3.5 small models / Qwen4Exp verify GDN decode
- **Why / evidence:** hipEngine fuses recurrence+norm+gate in Qwen4Exp row-split decode and Qwen35 `gdn_recurrent_rmsnorm_gate_lowp`, and conv+SiLU in `conv.hip`, but conv, alpha/beta projections and recurrence remain separate launches. The source's full layer megakernel (conv + decay/beta + recurrence + gated RMSNorm in one dispatch) gained 2.8-8.5% decode/verify on M5 Ultra by removing DRAM round-trips and 64-80 barriers; hipEngine has no GDP model and its partial fusions already capture part of the win.
- **Revisit plan:** First profile GDN layer launch/DRAM share on Qwen3.5-0.8B/4B and Qwen4-35B verify (M<=12) on gfx1100/gfx1151. Prototype folding conv (and decay/beta projection for small M) into the recurrent+norm+gate decode kernel using shared staging and per-head channel ownership, preserving exact arithmetic and the registered unfused fallback. Gate bit-exact outputs/state and decode/verify wall; pitfalls: LDS/register pressure, duplicate q/k conv across V-head groups, low payoff on weight-bound 35B decode. Model-family-specific to GDN decode/verify, not prefill.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/gdn.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/conv.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/linear-attention-ssm/fused-deltanet-gdp-conv-recurrence-norm-megakernel.md`

#### `gdn-decode-one-token-nontemporal-state` — One-token GDN decode step with the store in the update loop, then non-temporal state traffic (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 GDN decode recurrent state traffic
- **Why / evidence:** hipEngine already has `__builtin_nontemporal_load` for Laguna KV on gfx1100, but GDN recurrent-state reads/writes use normal cached loads/stores; the source measured 15.8% cold improvement on gfx906 by moving a 3.1 MB per-step state write/read off L2. On gfx11 a 1-3 MB per-layer state can evict weights from the 6 MB L2/Infinity Cache or 2 MB L2/MALL, so the cache-policy mechanism is portable and bit-exact.
- **Revisit plan:** First measure GDN state traffic vs weight-cache pressure on W7900/gfx1100 and 8060S/gfx1151 decode (cold and warm). Add a registered variant using non-temporal loads/stores (`__builtin_nontemporal_load/store` or gfx11 cache-policy intrinsics) for recurrent state and rollback snapshots in row-split/indexed decode, keeping the normal path as fallback. Gate bit-exact output/state and cold/warm decode; pitfalls: gfx11 cache-policy semantics differ from gfx906 glc/slc, warm-cache regressions, and L2/MALL size differences. Generalizes to all GDN decode/verify state writers.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/gdn.hip`; `hipengine/kernels/hip_gfx1100/attention/laguna_kv_attention.hip`
- **Corpus source:** `~/inference-optimization/techniques/linear-attention-ssm/gdn-decode-one-token-nontemporal-state.md`

#### `gdn-decode-transposed-zero-barrier` — Zero-smem, zero-barrier GDN decode with transposed state and streaming stores (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 GDN verify (M=2-8) and snapshot stores
- **Why / evidence:** hipEngine has a registered transposed-state decode kernel (`gdn_recurrence_norm_gate/f32_state_transposed/wave_value_t1`, transposed [v][k] state, warp shuffles, no shared memory or barriers) plus transpose kernels, but production selects row-split fused norm/gate and the transposed kernel writes core to a separate norm/gate launch. The source's M=8 verify win (GDN 0.88->0.39 ms/step) and streaming rollback-snapshot stores are not implemented in the verify chain.
- **Revisit plan:** First benchmark the registered transposed T=1 kernel against row-split on gfx1100/gfx1151. Extend the transposed zero-barrier layout to M=2-8 verify/chain with fused norm+gate and streaming/non-temporal snapshot stores, preserving the row-split/chain fallback. Gate bit-exact state/output parity and verify step wall; pitfalls: separate norm launch, verify tree/chain state-row ownership, and 8-byte/half4 loads need FP16/BF16 state or packed FP32 pairs. Generalizes to GDN verify paths across Qwen3.5/Qwen4Exp.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.py`; `tests/test_gpu_qwen4_exp_gdn_hip.py`; `hipengine/runtime/qwen4_exp_runner.py`
- **Corpus source:** `~/inference-optimization/techniques/linear-attention-ssm/gdn-decode-transposed-zero-barrier.md`

#### `gdn-decode-value-column-split` — Value-column split of a head across blocks in GDN decode (P3, confidence: medium)

- **Applies to:** gfx1100 96-CU single-request GDN decode
- **Why / evidence:** The source rejected value-column splitting overall (it lost at 4-256 sequences) but its separate-norm VS=8 variant cut 48-head c1 decode 15.0->8.8 us; hipEngine Qwen4Exp row-split decode launches one block per v-head (up to 48 on the Qwen3.8-Flash-Next geometry) on 96-CU gfx1100, leaving half the device idle at c1 while batched decode uses an indexed per-row grid. A c1-only split variant is therefore a plausible narrow win, not a general decode route.
- **Revisit plan:** Prototype a c1-only value-column-split variant (VS=4/8) with a separate norm kernel or last-block reduction for Qwen4Exp/Qwen3.8 GDN decode on gfx1100; select only when rows==1 or rows*heads is below CU count, keeping row-split/indexed for c>=2 and graphs. Gate bit-exact output/state, c1 decode/TTFT, and verify no regression at c4/c8; pitfalls: extra launches inside decode graphs, norm reduction order, and the source's multi-sequence regression. Model-specific to low-concurrency GDN decode.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/runtime/qwen4_exp_runner.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/linear-attention-ssm/gdn-decode-value-column-split.md`

#### low-level-gpu

#### `host-precomputed-magic-division` — Host-precomputed magic multiplier for device integer division (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 kernels with launch-fixed non-power-of-two divisors; all model families
- **Why / evidence:** Device integer division by launch-fixed values is portable to gfx11, and the technique replaces multi-instruction division sequences with a host-precomputed multiply-high/shift. hipEngine already specializes power-of-two shapes to shifts (docs/KERNELS.md Hy4 aligned fanout uses shifts; RDNA3-TUNING-GUIDE.md §5.12), but non-power-of-two per-launch divisors remain in mapping/grouping code; the win is narrow and cold-path/small-shape only.
- **Revisit plan:** Grep device hot/cold paths for / or % by launch-fixed non-power-of-two values (MoE grouping/tile maps, attention split counts, row geometry), precompute a magic multiplier/shift on the host and pass it as a scalar argument, and verify ISA has IMAD.HI/SHR rather than a division sequence. First check one hot kernel’s per-launch mapping; expected gain is narrow, gate on complete wall and bit-exact indices. Applies framework-wide across model families, not model-specific.
- **hipEngine pointers:** `docs/RDNA3-TUNING-GUIDE.md §5.12`; `docs/KERNELS.md`; `hipengine/kernels/hip_gfx1100/moe/group_scatter.hip`; `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/host-precomputed-magic-division.md`

#### `instruction-cache-hot-code-budget` — Instruction-cache budget: dead, cold and run-once code slows tuned kernels (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 large fused/hot kernels; all model families using fused chains
- **Why / evidence:** The technique shows never-executed/cold code and runtime branches inflate ICC misses and cost 7-9 us even when executed instruction counts are unchanged. hipEngine’s guide mentions code size only under unrolling (RDNA3-TUNING-GUIDE.md §5.4), not a per-phase hot-code budget; large fused kernels and runtime-selected variants (quant/paro_moe_ffn_fused.hip, linear_attn/qwen4_exp_gdn.hip, attention/laguna_kv_attention.hip) are plausible places to check, though the H200 effect may be smaller on gfx11.
- **Revisit plan:** Start with one large fused/hot kernel and compare static code size, per-PC hot-loop footprint and rocprofv3 no-instruction stalls for a compile-time variant versus a runtime-branch or compiled-in-unused path. Only split cold paths or instantiate variants if wall and SASS gates improve; avoid code-size bloat and keep the generic fallback. Generalizes to all fused families and the registry layer, not one model.
- **hipEngine pointers:** `docs/RDNA3-TUNING-GUIDE.md §5.4`; `hipengine/kernels/hip_gfx1100/quant/paro_moe_ffn_fused.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/attention/laguna_kv_attention.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/instruction-cache-hot-code-budget.md`

#### `opaque-pins-and-warp-uniform-indices` — SASS instruction diet: opaque asm pins on loop invariants and warp-uniform indices (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 issue-bound hot loops with invariant address/index math; all model families
- **Why / evidence:** The underlying mechanism (stop compiler rematerializing loop-invariant addresses, broadcast warp-uniform indices, hoist descriptor fields) is portable to LLVM/AMDGPU, and hipEngine already uses readfirstlane/uniform-ish index tricks in a few kernels (attention/qwen4_exp_qsa.hip, quant/gguf_iq_gemv.hip); RDNA3-TUNING-GUIDE.md §5.12 covers fixed-shape address specialization but not opaque pins or uniform-index broadcasts. NVIDIA ptxas/asm pin syntax and wgmma descriptor hoists do not transfer; the gain is issue-bound only and must be ISA/SASS-gated.
- **Revisit plan:** Choose one issue-bound hot loop (e.g., attention decode/verify or a quant GEMV) and inspect ISA for repeated invariant address/index arithmetic or lane-redundant index math; try hoisting into a scalar/readfirstlane broadcast or uniform register without adding spills, then compare VGPR/scratch and complete wall. Do not port opaque inline-asm pins blindly; gate on ISA and keep the original path. Generalizes across attention/MoE/GEMV families, not model-specific.
- **hipEngine pointers:** `docs/RDNA3-TUNING-GUIDE.md §5.12`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_iq_gemv.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/opaque-pins-and-warp-uniform-indices.md`

#### `sector-aware-shared-memory-staging` — Sector-aware shared-memory staging in storage order (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 staged quantized prefill/MoE kernels; all model families using LDS weight staging
- **Why / evidence:** hipEngine stages quantized weights into LDS in many prefill/MoE owners (quant/qwen4_exp_routed_f16.hip, gguf_nvfp4_selected_wmma.hip, gguf_q4_k_selected_prefill.hip, gguf_iq_wmma_prefill.hip, hip_gfx1151/gguf_tile256_prefill.hip), but the staging order is not documented as sector/storage-order-aware and the technique was not measured on AMD. The portable check is sectors/lines fetched per requested byte; TensorFold reports 13% prompt gain on GB10, and RDNA3-TUNING-GUIDE.md §5.1/§5.7 says staging must create reuse or repair a layout.
- **Revisit plan:** Inspect one staged prefill kernel’s global-to-LDS copy order against the packed weight storage layout (e.g., Qwen4Exp routed F16 or GGUF Q4_K selected prefill) and measure sectors per requested byte / load coalescing with rocprof or ISA inspection; if duplicate sector fetches appear, stage in storage order and compare full prefill wall plus bit-exact output. Gate per kernel and keep the existing staging path; this is exploratory and applies across quantized prefill families, not one model.
- **hipEngine pointers:** `docs/RDNA3-TUNING-GUIDE.md §5.1`; `docs/RDNA3-TUNING-GUIDE.md §5.7`; `hipengine/kernels/hip_gfx1100/quant/qwen4_exp_routed_f16.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_nvfp4_selected_wmma.hip`; `hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_selected_prefill.hip`; `hipengine/kernels/hip_gfx1151/gguf_tile256_prefill.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/sector-aware-shared-memory-staging.md`

#### `spread-fused-step-and-loads-before-stores` — Spread an issue-bound fused step across blocks and issue all loads before stores (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 fused per-token/small-shape glue kernels; all model families with fused glue
- **Why / evidence:** hipEngine has many fused per-token glue kernels (e.g., quant/paro_moe_ffn_fused.hip, fused/paro_silu.hip, fused/paro_combine.hip and Qwen4Exp norm/rotary/SiLU composites), and the technique’s two parts are portable: split an issue-bound single-block-per-token kernel across blocks when parallelism is low, and load all aliasing inputs into registers before stores. RDNA3-TUNING-GUIDE.md §7.10-§7.11 warns that extra launches/working-set tradeoffs dominate on gfx11, so this is exploratory; no hipEngine experiment isolates load-before-store aliasing.
- **Revisit plan:** Profile one fused per-token kernel at small token counts for single-wave/SM underfill and inspect ISA for reloads/serialized waits caused by stores through potentially aliasing pointers; add __restrict__/load-before-store first (cheap, bit-exact), and only split blocks/launches if the working set is sub-cache and the dispatch budget allows. Gate complete wall; do not add model-specific paths. Generalizes across fused glue families and the registry layer.
- **hipEngine pointers:** `docs/RDNA3-TUNING-GUIDE.md §7.10`; `docs/RDNA3-TUNING-GUIDE.md §7.11`; `hipengine/kernels/hip_gfx1100/quant/paro_moe_ffn_fused.hip`; `hipengine/kernels/hip_gfx1100/fused/paro_silu.hip`; `hipengine/kernels/hip_gfx1100/fused/paro_combine.hip`
- **Corpus source:** `~/inference-optimization/techniques/low-level-gpu/spread-fused-step-and-loads-before-stores.md`

#### methodology

#### `draft-model-compatibility-audit` — Draft-model availability search and tokenizer compatibility audit (P3, confidence: medium)

- **Applies to:** speculative decoding plugins (MTP, DFlash/DFlash2, DSpark) across all target models
- **Why / evidence:** A drafter must share token IDs with the target; model names and vocab_size are insufficient, and tokenizer fields can differ. hipEngine speculative loaders check vocabulary size in places, and tokenizer fixtures exist for some models, but there is no reusable audit that compares draft vs target tokenizer vocab, added tokens, normalizer, pre-tokenizer and decoder before integrating a new drafter.
- **Revisit plan:** Add a small CPU-only audit script/utility that, given target and draft model paths/revisions, checks for an MTP head, reports tokenizer field equality (vocab, added tokens, normalizer, pre-tokenizer, decoder), and records config geometry; wire the tokenizer check into speculative plugin admission. First step: implement the field-by-field tokenizer diff and run it on an existing DFlash/MTP pair. Gate: refuses mismatched tokenizer before GPU work; pitfalls: compare tokenizer contents not padded vocab_size, pin revisions, and remember a drafter trained on one target hidden state does not transfer across targets. Generalization: framework/speculative-plugin admission capability; currently only scattered vocab-size checks, so generalize to every drafter family.
- **hipEngine pointers:** `hipengine/speculative/laguna_dflash.py`; `hipengine/speculative/mtp_native.py`; `tests/test_live_laguna_gguf_tokenizer.py`; `docs/reference/DFLASH.md`
- **Corpus source:** `~/inference-optimization/techniques/methodology/draft-model-compatibility-audit.md`

#### `higher-bpw-vs-faster-lowbpw-matched-comparison` — Matched comparison: higher-bpw quant beats faster low-bpw quant for agent quality (P3, confidence: medium)

- **Applies to:** quant selection across GGUF/other weight formats; all model families
- **Why / evidence:** Comparing two quant widths only means something when binary, head, KV format, context allocation and batch are held fixed and speed, VRAM and quality are reported together. hipEngine has quality gates and quant benchmarks, but no reusable matched-width comparison report for choosing between a faster low-bpw and a higher-bpw quant.
- **Revisit plan:** Add a diagnostic report that runs two quant files for the same model with identical runtime settings and reports prefill/decode speed, VRAM headroom, teacher-forced KL/top-1/PPL against the same teacher and task battery results. First step: build the report from existing quality_gate/benchmark artifacts rather than new kernels. Gate: diagnostic/product decision input, not a kernel promotion gate; pitfalls: KL includes shared runtime effects, acceptance/drafting differences confound decode speed, and small quality samples only rank large gaps. Generalization: framework-wide quant-selection methodology; applies to every model family, not one quant.
- **hipEngine pointers:** `scripts/quality_gate.py`; `scripts/cross_engine_quality_gate.py`; `docs/EXECUTION-PROFILES.md`; `docs/BENCHMARK.md`
- **Corpus source:** `~/inference-optimization/techniques/methodology/higher-bpw-vs-faster-lowbpw-matched-comparison.md`

#### `noise-injection-error-probes` — Noise/error injection probes for KL resolution and error character (P3, confidence: medium)

- **Applies to:** KL/quality diagnostics for quantized kernels and low-bit weights across all models
- **Why / evidence:** Injecting known-energy noise into activations or weights calibrates the KL resolution of the eval and distinguishes systematic quant error from random rounding. hipEngine has one-ULP control perturbations in long-context/router diagnostics, but no reusable noise-injection probe for judging a small kernel KL change or characterizing quant error.
- **Revisit plan:** Add a diagnostic noise-injection hook to a teacher-forced evaluator (Gaussian noise scaled to row RMS in selected layers/components, seeded and recorded), and use it to measure the KL band of a small kernel change before rejecting it. First step: implement a CPU/GPU probe for one model path and compare matched-energy noise against the quantizer error. Gate: diagnostic only, never a production route; pitfalls: match noise to the change under test and avoid adaptive caches that change trajectories. Generalization: framework-wide quality diagnostic; currently only ad-hoc model-specific perturbation controls exist, so build it as shared evaluation tooling.
- **hipEngine pointers:** `scripts/qwen4exp_long_context_gate.py`; `scripts/gemma4_router_margin_diagnostic.py`; `scripts/quality_gate.py`
- **Corpus source:** `~/inference-optimization/techniques/methodology/noise-injection-error-probes.md`

#### `reasoning-length-overthinking-metric` — Reasoning length (overthinking) as a quant quality metric (P3, confidence: medium)

- **Applies to:** reasoning-capable models (Qwen4Exp/Flash-Next, Gemma 4, Muse Glimmer, Poolside/NemoChonk) and low-bit quant evaluation
- **Why / evidence:** A quant can preserve task accuracy while inflating reasoning tokens and decode cost, which fixed-text KL/NLL does not show. hipEngine has reasoning parsers, token budgets and task gates, but no reported reasoning-length/overthinking metric or hosted-vs-local length comparison.
- **Revisit plan:** Add a diagnostic that runs a few hard prompts at the model-recommended sampling over multiple seeds, records reasoning-token count, answer correctness, repetition/Wait counts and decode time, and compares against a near-lossless/reference arm; optionally teacher-force the reference trace through the candidate. First step: implement the measurement on an existing reasoning model through the public server/LLM path and store a compact artifact. Gate: diagnostic, not a production promotion gate until calibrated; pitfalls: temperature 0 is off-spec for thinking models, prompt rendering/reasoning_effort must match, and small samples are noisy. Generalization: framework-wide quality metric for reasoning models; currently absent across families, not model-specific.
- **hipEngine pointers:** `hipengine/generation/finish.py`; `hipengine/generation/constraints.py`; `scripts/agentic_coding_quality.py`; `docs/EXECUTION-PROFILES.md`
- **Corpus source:** `~/inference-optimization/techniques/methodology/reasoning-length-overthinking-metric.md`

#### `server-side-eval-endpoints` — Server-side KL eval, metrics and short-read endpoints (P3, confidence: medium)

- **Applies to:** serving layer for all models; quality metrics and short-prompt serving
- **Why / evidence:** Putting teacher-KL eval and placement/speculation telemetry in the serving binary ensures numbers come from the exact production configuration. hipEngine already has /metrics, /health and per-request HIPENGINE_INFO telemetry, but no server-side teacher-KL eval endpoint and no dedicated short-read path; it has separate offline quality scripts.
- **Revisit plan:** Evaluate a server-side eval endpoint or mode that reuses the serving engine configuration and teacher-logit fixture, plus expose existing placement/acceptance counters clearly in /metrics; only add a short-prompt fast path if profiling shows prefill setup dominates short chats. First step: add a read-only eval/status endpoint design and verify it does not compete with live traffic. Gate: numbers match offline quality_gate on a smoke fixture; pitfalls: eval competes for GPU/CPU, and short-read work must be accounted as prefill so decode metrics stay clean. Generalization: framework/serving-layer mechanism; currently hipEngine has model-specific offline eval scripts, so a server-side path would generalize across models.
- **hipEngine pointers:** `hipengine/server/api.py`; `hipengine/server/metrics.py`; `hipengine/server/readiness.py`; `docs/API.md`; `scripts/quality_gate.py`
- **Corpus source:** `~/inference-optimization/techniques/methodology/server-side-eval-endpoints.md`

#### `task-eval-vs-hosted-paired-significance` — Tiered task evals against the hosted model with paired significance (P3, confidence: medium)

- **Applies to:** model/quant task-quality evaluation across families; finalist promotion evidence
- **Why / evidence:** Paired task evaluation on the same rows, sampling settings and grader, with paired significance and token/time accounting, prevents over-reading small task differences. hipEngine task batteries compare candidates to strict and report pass counts, but do not provide paired hosted-reference significance or a tiered cost ladder.
- **Revisit plan:** Add a diagnostic report for finalists that runs candidate and a hosted/reference model on the same task rows/settings, records paired pass/fail differences, Wilson/paired intervals, output-token ratios, timeouts and cost, and labels cheap vs expensive tiers. First step: reuse the existing task-battery schema and add a paired-comparison artifact without changing the binding strict-relative gate. Gate: diagnostic; pitfalls: confirm actual sampling used by hosted APIs, report timeouts separately, and do not tune on the same rows used for claims. Generalization: framework-wide evaluation methodology; applies to all models/quants, not one family.
- **hipEngine pointers:** `scripts/agentic_coding_quality.py`; `scripts/qwen4exp_active_task_checks.py`; `docs/EXECUTION-PROFILES.md`; `benchmarks/prompts/quality-gate-gold-v1.jsonl`
- **Corpus source:** `~/inference-optimization/techniques/methodology/task-eval-vs-hosted-paired-significance.md`

#### `teacher-mass-masked-kl-buckets` — Separate KL on high-teacher-mass positions (mask chat-template prompt tokens) (P3, confidence: medium)

- **Applies to:** teacher-logit KL quality evaluation for chat-templated instruction models across families
- **Why / evidence:** Chat-template system/user tokens are loss-masked in post-training and have high-entropy teachers that can dominate an all-position KL mean and misrank builds. hipEngine reports KL by scope/category but does not separate high-teacher-mass positions from masked prompt tokens.
- **Revisit plan:** Record teacher top-k mass per position in the teacher-forced capture and report KL both over all positions and over positions whose teacher top-k mass exceeds a threshold (for example 0.995), plus the prompt-mask bucket. First step: add teacher-mass and bucket fields to the existing capture/evaluator output without changing the binding gate. Gate: both columns reported; pitfalls: per-position masking is preferable to per-sequence selection, and the truncated top-k estimator must be stated. Generalization: framework-wide chat-model quality metric; applies to every chat-templated model, not just one quant experiment.
- **hipEngine pointers:** `hipengine/benchmark/execution_profiles.py`; `scripts/quality_gate.py`; `scripts/gemma4_teacher_forced_gate.py`
- **Corpus source:** `~/inference-optimization/techniques/methodology/teacher-mass-masked-kl-buckets.md`

#### model-specific

#### `approximate-late-layer-state-long-prompts` — KVA: approximate late-layer state for long cold prompts (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Qwen3.8-Flash-Next/Qwen4Exp long cold prompts
- **Why / evidence:** The source's KVA runs layers 0-35 exactly, layers 36-47 state-only (GDN recurrent/conv, QSA K/V pages, indexer keys) plus a full 2048-token tail, gaining 11-28% prompt speed at 14K-30K tokens at a measured quality cost; split 24 dropped facts and failed agent runs. hipEngine has no approximate late-layer prefill mode and its production model-quality gate is strict, so this is a quality-risk exploratory candidate rather than a direct speed fit.
- **Revisit plan:** First run a quality-gated experiment on Qwen3.8-Flash-Next/Qwen4Exp long prompts: implement a capability/shape-gated late-layer state-only prefill path (write GDN/conv state and QSA K/V/indexer pages; skip attention output/o_proj/MoE) for layers >=36 with a full-resolution tail, and measure the operator/model-quality gate (gold-text NLL, retrieval and task battery) before speed. Only pursue if a quality-safe split passes; pitfalls: source split 24 failed agent runs, QSA block selection/indexer dependencies, and default-off would need a named failure cause. Model-family-specific to Qwen4Exp/Flash-Next long prompts.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_runner.py`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `docs/EXECUTION-PROFILES.md`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/approximate-late-layer-state-long-prompts.md`

#### `cuda-graph-streaming-audio-codec` — Streaming audio codec as Triton kernels replayed from CUDA graphs (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 VibeVoice TTS codec streaming
- **Why / evidence:** hipEngine's VibeVoice codec is already native HIP streaming kernels with per-frame conv carry and a bulk multi-frame decode (`vibevoice_tts_decoder.py`, `vibevoice_encoder.py`, `vibevoice/encoder.hip`), but it runs eager; the source's 6 ms->0.7 ms per frame was mostly replacing PyTorch/Triton with fused kernels, which hipEngine already did. The remaining portable mechanism is HIP-graph replay of per-frame codec encode/decode with double-buffered conv state to cut launch overhead.
- **Revisit plan:** First profile per-frame encode/decode launch overhead in VibeVoice TTS on gfx1100/gfx1151; only if launch-bound, capture per-frame codec encode/decode into HIP graphs with double-buffered conv state (one graph per direction and capacity). Preserve bit-exact streaming vs eager, state reset/lifetime, and graph ownership; pitfalls: per-frame fixed shapes, streaming tails, graph capture cost on short utterances, and the source's Triton software-pipeline depth is not portable. Model-specific to streaming audio codecs, but the graph pattern generalizes to other streaming codecs.
- **hipEngine pointers:** `hipengine/runtime/vibevoice_tts_decoder.py`; `hipengine/runtime/vibevoice_tts_session.py`; `hipengine/runtime/vibevoice_encoder.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/cuda-graph-streaming-audio-codec.md`

#### `duplex-speech-resumable-engine-request` — Full-duplex speech as one resumable engine request growing one position per frame (P3, confidence: low)

- **Applies to:** framework serving layer: resumable growing request for streaming speech
- **Why / evidence:** The source serves each full-duplex speech conversation as one long-lived engine request whose prompt grows one position per 133 ms frame, reusing the scheduler's KV/GDN state and graphs while audio hooks run in the same step; Haru itself is not supported by hipEngine. The mechanism is model-agnostic serving-layer infrastructure that could serve hipEngine's VibeVoice TTS/ASR streaming sessions (currently separate runtimes outside the engine request lifecycle).
- **Revisit plan:** Prototype a generic growing-request append path in the engine loop/scheduler: append one token/position per frame to an active request while preserving KVLiveSpans/GDN state and graph safety, with pre/post-forward hooks for audio encode/decode. Use it for VibeVoice TTS/ASR streaming and gate bit-exact vs separate-session output plus per-frame latency; pitfalls: KV capacity growth/reservation, scheduler fairness, cancellation, codec state, and Haru model support is out of scope. Framework/serving-layer generalization.
- **hipEngine pointers:** `hipengine/generation/engine_loop.py`; `hipengine/generation/qwen4_exp_gguf.py`; `hipengine/runtime/vibevoice_tts_session.py`; `docs/ARCHITECTURE.md`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/duplex-speech-resumable-engine-request.md`

#### `live-streaming-asr-decoding` — Live streaming ASR decoding: cache-aware RNN-T vs throttled re-decode vs rolling Whisper windows (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Moonshine / VibeVoice ASR streaming
- **Why / evidence:** hipEngine has the Moonshine `shisa-realtime-asr-0.92b` runtime (full-utterance encoder-decoder with fixed caches and four graph buckets, internal runtime/benchmark surface) and VibeVoice ASR 60-second chunks, but no live streaming transcription API or cache-aware streaming checkpoint. The source showed cache-aware Parakeet streaming first text in ~1.15 s vs ~10 s for rolling Whisper; a throttled incremental re-decode driver over resident ASR is the portable path.
- **Revisit plan:** First decide the model path: prefer a cache-aware streaming checkpoint with incremental commit if adding streaming ASR; for current Moonshine/VibeVoice, prototype a throttled incremental re-decode/streaming driver (encode committed audio chunks, commit text incrementally, avoid rolling Whisper reconciliation) and measure first-text latency, VRAM, and WER. Pitfalls: Moonshine full-utterance cross-attention is not cache-aware, VibeVoice 60 s chunk boundaries, no public audio API yet, host/streaming lifecycle. Model-specific to ASR but the streaming driver generalizes across ASR runtimes.
- **hipEngine pointers:** `docs/model-cards/MOONSHINE.md`; `docs/model-cards/MODEL-VIBEVOICE-ASR.md`; `hipengine/runtime/moonshine.py`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/live-streaming-asr-decoding.md`

#### `persistent-pinned-engram-gather-threads` — Persistent pinned gather threads with atomic row claiming and layer-ordered readiness (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Hy4 SSD Engram / large Qwen4 PLE page-miss gather
- **Why / evidence:** The source's persistent pinned worker threads with atomic row claiming and per-layer readiness were parked: cached-row decode gained only +0.49% (below the 0.5% kill line), though layer-1 readiness p99 fell from 2.8 ms to 29 us. hipEngine Hy4/Qwen4 gathers run synchronously on the calling thread (Hy4 pread/unique; Qwen4 staging ring), so the mechanism is absent but only worth testing where row latency is exposed (SSD/cold page misses).
- **Revisit plan:** Only pursue for Hy4 SSD-backed Engram or large Qwen4 PLE page-miss gathers: first measure per-layer gather wait/p99 on cold Hy4 decode. Prototype a small persistent pinned worker pool with atomic row claiming and per-layer readiness, reusing `EngramRowReader`/PLE staging and overlapping with layer 0. Gate decode tok/s (kill if <0.5% on cached rows), p99 row wait, and byte-identical logits; pitfalls: CPU affinity/thread lifecycle, GIL/numpy release, pinned staging, memory pressure. Generalizes to off-GPU row-gather tables.
- **hipEngine pointers:** `hipengine/loading/hy4_engram.py`; `hipengine/loading/qwen4_exp_materialize.py`; `hipengine/runtime/qwen4_exp_runner.py`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/persistent-pinned-engram-gather-threads.md`

#### `runtime-control-vector-steering` — Runtime activation steering: control vectors and neuron directions applied to the residual stream (P3, confidence: low)

- **Applies to:** framework post-layer residual steering hook (all models)
- **Why / evidence:** The source adds a post-layer residual projection/addition with per-request device-side scale (0 MiB VRAM, ~0% speed, graph-safe), but it destabilized multi-turn tool use (repeated bash verification loops) and ships off. hipEngine has no runtime activation-steering hook; the mechanism is a generic post-layer framework feature, but the source evidence shows real quality/task risk and no proven benefit.
- **Revisit plan:** If pursued, implement a generic post-layer residual steering plugin (project or add mode, per-request scale read from device for graph capture, zero-dose no-op) with operator/bit-exact zero-dose tests and a model-quality/task battery; first step is a quality experiment on a small model (e.g., Qwen3.5-4B) checking tool-use stability before serving exposure. Pitfalls: observed multi-turn tool-use destabilization, no proven benefit, and default-off would need a named observed-failure cause. Framework-level hook, not model-specific.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_runner.py`; `docs/EXECUTION-PROFILES.md`; `docs/ARCHITECTURE.md`
- **Corpus source:** `~/inference-optimization/techniques/model-specific/runtime-control-vector-steering.md`

#### moe

#### `deepgemm-masked-grouped-gemm-topk-slots` — Masked grouped-GEMM scheduler with per-(token, top-k) output slots (P3, confidence: medium)

- **Applies to:** grouped MoE prefill scheduler across Qwen3/Qwen4Exp/NemoChonk/Gemma4/Hy4
- **Why / evidence:** hipEngine has device tile maps, per-lane ordered combine and no atomic float combine, but still launches count/prefix/scatter/tile-map prep kernels before grouped prefill; a persistent masked scheduler could remove prep and tail imbalance. The sm100 Mega MoE parts (tcgen05/TMA multicast) do not transfer; the scheduler and slot layout are portable to gfx11 WMMA.
- **Revisit plan:** Generalization: proposed for hipEngine's grouped MoE prefill path, not one model; the masked scheduler and atomic-free per-(token,top-k) slot layout apply to every grouped MoE family (Qwen3, Qwen4Exp, NemoChonk, Gemma4, Hy4) and to the registry-level grouped-MoE layer. First step: measure current group_count/prefix/scatter/tile-map launch cost and per-expert tile tail on Qwen4Exp p512/p1024 and NemoChonk prefill; if material, prototype a persistent WMMA masked scheduler reading per-expert counts directly and writing per-slot outputs for the existing ordered combine. Pitfalls: keep compact row/lane layout for WMMA, no TMA multicast or grid sync on gfx11, deterministic per-row arithmetic and fixed-order combine, linear O(G) walk is fine for 512 experts.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/moe/group_scatter.hip`; `hipengine/runtime/qwen4_exp_runner.py`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/deepgemm-masked-grouped-gemm-topk-slots.md`

#### `distance-decaying-asymmetric-draft-moe-safehighk` — Distance-decaying asymmetric draft MoE routing (SafeHighK) with free anchor-expert union reuse (P3, confidence: medium)

- **Applies to:** high-top-k speculative verify (Qwen4Exp, NemoChonk MTP)
- **Why / evidence:** During M>=2 verify, keeping the anchor exact while giving draft tokens a decaying new-expert budget can cut unique expert weight streams; the source measured +14.5% MTP on Mistral 5 top-10 with anchor exact. hipEngine's Qwen4Exp and NemoChonk MTP are both top-10/512 and currently use exact dedup, so this is a quality-gated verify-economics candidate, not a kernel-only change.
- **Revisit plan:** Generalization: proposed for top-10/512 MTP models (Qwen4Exp and NemoChonk) but the mechanism generalizes to any high-top-k speculative verify MoE, and the anchor-exact/draft-budget policy belongs in the shared verify-route layer rather than a model-specific kernel; not inherently model-specific, though quality/acceptance must be gated per model. First step: replay captured verify routes for Qwen4Exp/NemoChonk at widths 2-8, measure unique-expert reduction and acceptance impact of decaying draft budgets, then implement the policy in the verify route map and run model-quality + MTP economics gates. Pitfalls: anchor must remain exact, pruned slots must not leak into combine, aggressive budgets lower acceptance (source 1.05 lost net throughput), exact token-for-token AR parity is lost.
- **hipEngine pointers:** `docs/model-cards/MODEL-NEMOCHONK.md`; `hipengine/kernels/hip_gfx1100/quant/qwen4_exp_routed_f16.hip`; `benchmarks/EXPERIMENTS.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/distance-decaying-asymmetric-draft-moe-safehighk.md`

#### `shortcut-moe-mixer-concurrency-metal` — Shortcut Latent MoE and mixer concurrency inside MTLDispatchTypeConcurrent (P3, confidence: medium)

- **Applies to:** NemoChonk / Mistral 5 shortcut_moe_pos1 on gfx1151
- **Why / evidence:** NemoChonk is hipEngine's model with `shortcut_moe_pos1`: routed MoE reads pre-mixer norm and is independent of the GDP/sparse-MQA mixer, exactly the dependency the source overlaps on Metal. hipEngine has no Metal concurrent encoder and ROOFLINE §12.12 measured zero cross-queue kernel overlap on gfx1100 two-stream MoE decode, so this needs a real gfx11 concurrency test or a fused co-scheduled kernel, not a stream-label change.
- **Revisit plan:** Generalization: inherently model-specific to the shortcut_moe_pos1 architecture (only NemoChonk / Mistral 5 currently exposes it in hipEngine); it does not generalize to standard post-mixer MoE models, though the concurrency-audit method applies framework-wide. First step: profile NemoChonk gfx1151 M=1/MTP decode mixer vs routed-MoE stages and verify scratch buffer disjointness; run a rocprof concurrency stop-gate test for any multi-stream or fused GDP/MoE kernel and keep it only if real overlapping timestamps appear. Pitfalls: shared expert reads post-mixer norm and must not move; norm_b/moe scratch must not alias mixer buffers; exact output parity is required; gfx11 queue scheduling may serialize streams as in ROOFLINE §12.12.
- **hipEngine pointers:** `docs/model-cards/MODEL-NEMOCHONK.md`; `hipengine/models/nemochonk.py`; `hipengine/runtime/nemochonk_device.py`; `docs/ROOFLINE.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/shortcut-moe-mixer-concurrency-metal.md`

#### `stream-k-weight-streaming-moe` — Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges (P3, confidence: medium)

- **Applies to:** large-T grouped MoE prefill across Qwen3/Qwen4Exp/NemoChonk/Gemma4/Hy4
- **Why / evidence:** hipEngine's grouped prefill streams expert weight tiles through a static tile grid; a persistent cost-balanced stream-K could balance skewed experts and reduce weight re-decodes for large T, as the source's H200 WGS path did. The implementation is large: no TMA/wgmma/PDL on gfx11, so a gfx11 analogue would need persistent WMMA CTAs, LDS staging and deterministic fixed-order split-unit fixups.
- **Revisit plan:** Generalization: proposed as a framework-level grouped-MoE prefill scheduler, not model-specific; it applies to any grouped MoE family with skewed expert rows (Qwen3, Qwen4Exp, NemoChonk, Gemma4, Hy4) and would live behind the registry grouped-MoE layer. First step: measure per-expert row distributions, weight bytes and ideal HBM floor for Qwen4Exp p512/p1024/p4096 and NemoChonk prefill; build only if the grouped tile map leaves a material gap. Pitfalls: replace FP32 split atomics with deterministic fixed-order partials; no TMA/wgmma/PDL on gfx11; persistent grid sizing and graph capture; source serving re-read experts per 64-token job when jobs were too small.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/quant/qwen4_exp_routed_f16.hip`; `hipengine/kernels/hip_gfx1100/moe/group_scatter.hip`; `docs/ROOFLINE.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/stream-k-weight-streaming-moe.md`

#### `verify-consensus-singleton-tail-pruning` — Verify-consensus singleton-tail MoE expert pruning (Swift routing) (P3, confidence: medium)

- **Applies to:** Qwen4Exp and NemoChonk MTP/verify (top-10/512)
- **Why / evidence:** Both Qwen4Exp and NemoChonk use 512-expert top-10 routing, where verify touches many singleton tail experts; pruning only low-confidence singletons while keeping shared (u_cnt>=2) experts cut verify traffic and lifted Apple M5 MTP +10-14.5%. hipEngine currently keeps exact verify and unique-expert dedup; this is an approximate routing candidate that needs quality and acceptance gates because it breaks token-for-token AR parity.
- **Revisit plan:** Generalization: proposed for top-10/512 verify models (Qwen4Exp, NemoChonk), but the singleton-tail/consensus rule generalizes to any high-top-k speculative verify MoE and belongs in the shared verify-route/combine layer rather than a model kernel; not inherently model-specific, though exact-token contracts and acceptance must be checked per model. First step: offline-replay real Qwen4Exp/NemoChonk verify routes at widths 2-8 to measure unique-expert bytes saved and acceptance loss; implement the filter in verify route map + combine active mask and run full model-quality and MTP economics gates. Pitfalls: pruned slots must be masked out of combine; aggressive rank thresholds lower acceptance; NemoChonk/Qwen4Exp exact verify parity is lost; no default-off flag without a concrete cause.
- **hipEngine pointers:** `docs/model-cards/MODEL-NEMOCHONK.md`; `hipengine/kernels/hip_gfx1100/quant/qwen4_exp_routed_f16.hip`; `benchmarks/EXPERIMENTS.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/verify-consensus-singleton-tail-pruning.md`

#### `verify-pass-expert-gemv-tuning` — Multi-position expert GEMV prologue and occupancy tuning (P3, confidence: medium)

- **Applies to:** multi-position verify MoE across Qwen4Exp/NemoChonk/Gemma4/Inkling
- **Why / evidence:** The source lists four portable verify knobs: fewer K-units in flight for VGPR occupancy, grouping-kernel zeroing of k-split outputs, batched LM head, and once-per-layer routing/activation. hipEngine has batched verify heads and route maps (VerifyMapKernel, NemoChonk rowtile8 LM head, sorted MXFP4 verify), but per-block routing/activation duplication and k-split zeroing/occupancy have not been audited across its verify paths.
- **Revisit plan:** Generalization: proposed for multi-position verify across hipEngine's MTP/verify MoE paths (Qwen4Exp, NemoChonk, Gemma4, Inkling) and should be implemented in shared verify/grouping/head owners, not one model kernel; not inherently model-specific, though CDNA wave64/MFMA occupancy numbers do not transfer directly to wave32 gfx11. First step: profile NemoChonk and Qwen4Exp verify passes (widths 2-8) per block for routing/activation setup, k-split zeroing and occupancy; test one-k-unit VGPR occupancy, fuse zeroing into the grouping/map kernel, and ensure LM head/activation are computed once per pass/layer. Pitfalls: preserve exact verify parity where claimed; don't reuse a <=8-row batched head for larger rows (source bug); measure full pass and acceptance, not only kernel microbench.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/quant/qwen4_exp_routed_f16.hip`; `hipengine/runtime/nemochonk_device.py`; `docs/model-cards/MODEL-NEMOCHONK.md`; `benchmarks/EXPERIMENTS.md`
- **Corpus source:** `~/inference-optimization/techniques/moe/verify-pass-expert-gemv-tuning.md`

#### multi-gpu

#### `compressed-activation-exchange-over-pcie` — Quantized activation exchange over a slow PCIe link (Q8_0 or f16 + row scale, windowed pipelining) (P3, confidence: high)

- **Applies to:** planned TP2/EP exchange over PCIe (gfx1100)
- **Why / evidence:** Quantized Q8_0 (or f16+row-scale) activation exchange halves prefill/verify bytes on slow PCIe; source q4x cut 4K prefill exchange 409.7->236.4 ms and qfnx cut partial wait 469->27 ms, while decode was latency-bound and gained nothing. It is a concrete transport optimization once a TP2 or expert-split exchange exists, but must be qualified for verification-width KL cost.
- **Revisit plan:** Only after a working TP2 exchange baseline: benchmark BF16 vs Q8_0 exchange at prefill chunks and each verify width, cache metadata in remote VRAM, and keep decode uncompressed. Gate on model-quality KL at the widest enabled verification bucket, not just layer parity.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`; `hipengine/runtime/qwen35_gguf_runner.py`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/compressed-activation-exchange-over-pcie.md`

#### `hybrid-dual-resident-pp2-prefill-tp2-decode` — Hybrid dual-resident micro-batched PP=2 prefill with seamless TP=2 decode (P3, confidence: high)

- **Applies to:** planned TP2 prefill on asymmetric dual-GPU PCIe (W7900 + 7900 XTX)
- **Why / evidence:** Directly attacks the TP2 prefill all-reduce bottleneck on an asymmetric no-P2P PCIe pair by mirroring complement TP shards (+3.52 GB/GPU) and running PP2 micro-batches for prefill before switching back to TP2 decode; source measured pp=512 389.9->262.3 ms (1.49x) on 2x3090. hipEngine's dense Qwen3.8-27B TP2 pair has spare VRAM on W7900/7900 XTX and is PCIe-bound in prefill, so this is a plausible post-baseline optimization.
- **Revisit plan:** After a TP2 AR baseline exists, profile prefill all-reduce share on the W7900/7900 XTX pair; only if it is large and per-GPU VRAM can hold full layers, prototype complement-shard PP2 prefill with micro-batches and a bidirectional KV sync, then verify TP2 decode graphs and draft taps. Watch VRAM asymmetry and KV sync cost.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/hybrid-dual-resident-pp2-prefill-tp2-decode.md`

#### `lock-free-cross-gpu-handoff-mapped-host-wait-value` — Lock-free cross-device handoff via flags in mapped write-combined host memory (cuStreamWaitValue32/WriteValue32) (P3, confidence: high)

- **Applies to:** planned TP2/PP/EP host-staged handoff on gfx11
- **Why / evidence:** Publishes data into mapped pinned host memory with sequence flags and stream wait/write ops, measured at 24.2 us/4KB hop vs 38.6 us for cuMemcpyAsync on a no-P2P pair and used in CUDA graphs; it is a concrete primitive for hipEngine's planned no-P2P TP2/PP exchange. hipEngine's TP2 plan warns to prototype explicit events/buffers and avoid persistent GPU spin-wait barriers, so it is a later transport option after basic RCCL/peer-copy.
- **Revisit plan:** Probe HIP stream memory ops or a one-thread spin kernel on gfx11 with mapped host memory, separate coherent flags from WC payload, use graph-safe static flags, and stress repeated buffer reuse and teardown. Keep explicit producer/consumer events and a timeout so a dead rank cannot hang the GPU.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md`

#### `output-head-row-split-under-tp` — Output head split by vocabulary rows under tensor parallelism (2.36x, not 3x, and the exactness gate) (P3, confidence: high)

- **Applies to:** planned TP2 vocabulary-head sharding on gfx1100
- **Why / evidence:** Splits the output head by vocabulary rows across TP ranks, cutting the head 835->354 us on 3x MI50 with bit-exact join; it also shows the speedup is 2.36x not 3x and exactness requires whole quant rows plus the same reduction order (draft-head split lost 14% acceptance). hipEngine's TP2 campaign explicitly defers vocabulary-row head sharding until after AR, so this is a later, well-defined optimization.
- **Revisit plan:** After TP2 AR is correct, measure the head share; if material, shard whole quant blocks across ranks with identical per-row reduction order and lower-id tie-breaking, and verify greedy logits bit-equal. Do not shard the MTP draft head unless draft acceptance is bit-equal.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/output-head-row-split-under-tp.md`

#### `pipeline-parallel-layer-split` — Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks) (P3, confidence: high)

- **Applies to:** future multi-GPU capacity route for models exceeding one GPU
- **Why / evidence:** Assigns contiguous layer blocks to GPUs and passes only the residual stream (plus draft taps) across boundaries; source shows PP2 wins M=1 decode for small-active MoE on no-P2P PCIe but loses prefill/spec to expert split and loses pure decode to TP3 on 3x MI50. hipEngine's PLAN reserves PP for very large models but has no runtime; it is a capacity fallback rather than the first TP2 target.
- **Revisit plan:** Only pursue when a target model cannot fit one GPU and TP2 capacity is insufficient; first measure the cut and per-stage KV/state cost on the target pair, account for draft tap forwarding and prefill buffer sizing, and compare against TP2 on the same host. Do not assume PP beats TP for dense decode.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/pipeline-parallel-layer-split.md`

#### `sharded-lm-head-post-copy-scheduler-fence` — Vocab-sharded multi-GPU lm_head with narrow post-copy scheduler fence and pitched D2H (P3, confidence: high)

- **Applies to:** future PP/layer-split multi-GPU lm_head on PCIe
- **Why / evidence:** Shards an untied large-vocab output head across layer-split PCIe GPUs, broadcasting tiny hidden vectors, recording a narrow post-copy event so local shard GEMM overlaps remote shards, and using pitched async D2H; measured 2.14-2.47x head speed and 100% bit-exact logits on 3x TITAN X. It is relevant if hipEngine builds a PP/layer-split path for capacity, though it depends on that multi-GPU runtime.
- **Revisit plan:** After a PP/layer-split baseline exists, shard untied output head rows across stage GPUs, record the activation-copy event narrowly so the local shard overlaps remote shards, and keep full-vocab logits via pitched D2H. Avoid keeping an extra canonical head copy unless fallback requires it.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/sharded-lm-head-post-copy-scheduler-fence.md`

#### `vocab-sharded-sampling-across-gpus` — Sampling over a vocab-split lm_head across GPUs (local reduce, tiny gather) (P3, confidence: high)

- **Applies to:** planned TP2 vocabulary-head sampling on gfx1100
- **Why / evidence:** When the lm_head is split by vocabulary rows, reduce each shard locally (argmax or top-k) and exchange only tiny (value, id) candidates, with ties to the lower id and a full-logit fallback for penalties/grammar; q38x on a no-P2P 2x3090 pair cut logit traffic from ~6 MB to ~1.5 KB/step. hipEngine's TP2 campaign defers vocab-row sharding and requires rank-0-equivalent sampler behavior, so this is the companion candidate to output-head sharding.
- **Revisit plan:** After head sharding, implement local argmax/top-k with lower-id tie-breaking and a rank-0-equivalent merge; keep full-logit gather for penalties, min-p/top-p without cap, grammar masks, and logprobs. Verify deterministic equivalence against the unsplit sampler before serving.
- **hipEngine pointers:** `docs/reference/TENSOR_PARALLEL.md`; `docs/PLAN.md:74-152`; `docs/campaigns/QWEN38-27B-GFX1100-TP2.md`; `hipengine/distributed/__init__.py`; `hipengine/server/api.py:1641-1665`
- **Corpus source:** `~/inference-optimization/techniques/multi-gpu/vocab-sharded-sampling-across-gpus.md`

#### numerics

#### `coarse-block-int8-activation-quant` — Int8 decode activations with one scale per 256 values (P3, confidence: low)

- **Applies to:** DP4A/int8 expert kernels across Qwen4Exp/Hy4/GGUF paths
- **Why / evidence:** The source uses one FP32 int8 scale per 256 activation values to match 256-wide weight superblocks and found KL parity against a per-32 FP8 reference on a 2-bit build. hipEngine's DP4A/int8 paths use per-32/per-block scales aligned to GGUF blocks; a 256-wide scale could cut scale loads/rescales, but the quality risk on near-lossless weights is unmeasured.
- **Revisit plan:** Generalization: proposed for int8/DP4A expert and dense dot-product kernels; the coarser activation-scale mechanism generalizes to every int8/DP4A path and quant format rather than one model, and belongs in the shared activation-quantization layer. First step: measure activation-quant/rescale overhead in Qwen4Exp Q4_K DP4A and Hy4 selected_dot4 decode, then A/B per-256 vs current per-32/block scales on production weights with the operator and model-quality gates. Pitfalls: outlier and near-lossless-weight sensitivity, preserve the int8 operand permutation and amax=0 guard, coarser scale changes arithmetic and may fail current KL/task gates.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_selected_prefill.hip`; `hipengine/kernels/hip_gfx1151/hy4_expert_i8.hip`; `docs/KERNELS.md`
- **Corpus source:** `~/inference-optimization/techniques/numerics/coarse-block-int8-activation-quant.md`

#### `emulate-reference-precision-without-native-format` — Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format (P3, confidence: medium)

- **Applies to:** FP8/bf16-trained references on gfx11 (NemoChonk W8/FP8, Inkling NVFP4, future DeepSeek-family)
- **Why / evidence:** gfx11 has no FP8 tensor cores, and the source shows plain FP16 substitution drifts measurably from an FP8/bf16 reference while emulating E4M3/bf16 rounding at the reference's points in FP32 epilogues preserves quality. hipEngine has BF16/FP16 WMMA and explicit rounding boundaries, but does not systematically emulate reference E4M3 activation rounding where a model's reference does.
- **Revisit plan:** Generalization: this is a precision-layer mechanism for any FP8/bf16-trained model running on a backend without native FP8, not one model; it generalizes across model families and the shared quantization/precision registry, though which models actually need fake-FP8 rounding is model-specific. First step: audit supported/planned FP8-reference paths (NemoChonk W8/FP8 indexer/KV, Inkling NVFP4, any FP8 weight-only model) and compare KL with/without fake E4M3 rounding at reference points; fuse fake-FP8/bf16 rounding into existing epilogues and keep residual/norms/router FP32. Pitfalls: only round where the reference rounds, avoid global FP16 substitution, bit manipulation cost, and validate with the model-quality gate; not all BF16-native models need emulation.
- **hipEngine pointers:** `docs/KERNELS.md`; `docs/model-cards/MODEL-NEMOCHONK.md`; `docs/EXECUTION-PROFILES.md`
- **Corpus source:** `~/inference-optimization/techniques/numerics/emulate-reference-precision-without-native-format.md`

#### `fast-math-intrinsics-activations` — Fast-math intrinsics for sigmoid, SiLU and normalizers (and when to avoid them) (P3, confidence: medium)

- **Applies to:** activation/softmax/sigmoid epilogues across models
- **Why / evidence:** hipEngine uses accurate `expf`/`log1pf` in GDN sigmoid/softplus, softmax normalizers and many SiLU epilogues (some routed F16 paths already use `__expf`). The source found selective rcp/`__expf` gains of ~3% on B1 epilogues while most per-case wins vanished end-to-end, and kept router sigmoid exact.
- **Revisit plan:** Generalization: proposed for hot activation/softmax epilogues across hipEngine (GDN, attention gate, SiLU, softmax normalization) and should be evaluated in shared kernel helpers, not a model-specific kernel; it is framework-wide and backend-portable, though gains are workload-dependent. First step: profile full-objective decode/prefill for sigmoid/SiLU/softmax-normalizer instruction cost on gfx1151/gfx1100, then test targeted `__expf`/`__fdividef`/rcp.approx swaps on the top sites while keeping router/top-k exact and avoiding global `--use_fast_math`. Pitfalls: per-case wins often vanish; same form must be used where prefill/decode parity is required; check what the intrinsic already emits before swapping; validate with operator and model-quality gates.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip`; `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/moe/router.hip`
- **Corpus source:** `~/inference-optimization/techniques/numerics/fast-math-intrinsics-activations.md`

#### `fast-rope-sincos-range-reduction` — Fast RoPE sin/cos: Cody-Waite reduction and avoiding Payne-Hanek local memory (P3, confidence: medium)

- **Applies to:** Qwen4Exp QSA/vision MRoPE and PARO rotary kernels
- **Why / evidence:** hipEngine's QSA rotary kernels compute `powf(theta, exponent)` plus `cosf`/`sinf` per element, and PARO rotary uses accurate `sincosf`; the source shows Cody-Waite reduction + hardware `__sincosf` (or a register-only Payne-Hanek slow path for bit-exactness) removes expensive libm reduction/stack frames at long context. Source table-only variants lost on H200, so this is a profile-first candidate.
- **Revisit plan:** Generalization: currently identified in Qwen4Exp QSA/vision and PARO rotary, but the mechanism generalizes to every RoPE/MRoPE kernel and the shared rotary layer across models and backends; not model-specific. First step: profile QSA/paro rotary kernels at decode and long-context prefill, precompute inverse frequencies instead of `powf`, and test Cody-Waite + `__sincosf` (with a register-select Payne-Hanek fallback for strict/bit-exact paths) against current outputs and model-quality gate. Pitfalls: fast sincos is not bit-exact (5e-7 error); Cody-Waite constant exact range ~3e6; table-only variants lost in the source; preserve long-context angle accuracy and strict fallback.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/rotary/paro_rotate.hip`
- **Corpus source:** `~/inference-optimization/techniques/numerics/fast-rope-sincos-range-reduction.md`

#### `lazy-online-softmax-rescaling` — Lazy online-softmax rescaling with a stale max (P3, confidence: low)

- **Applies to:** online-softmax attention across Qwen4Exp/Gemma4/NemoChonk/dense paths
- **Why / evidence:** hipEngine online-softmax kernels rescale O and l whenever the running max moves; the source's lazy threshold (rescale only past offset+8 log2 units) gained ~10% on H200 verify but its stale-max design lost and an RTX 5090 skip-rescale test showed no change. On gfx11 attention it is profile-dependent and changes numerics, so only worth testing if rescale/max-reduction counters show a bottleneck.
- **Revisit plan:** Generalization: framework-wide attention optimization, not model-specific; it applies to any online-softmax attention kernel/backend, but should be gated on measured rescale/max-reduction cost on gfx11 rather than ported wholesale. First step: profile attention kernels on gfx1151/gfx1100 for O-rescale and row-max share; only if material, test a thresholded stale-offset scheme with FP32 P (offset+8 log2) and exact quality gate, keeping a strict fallback. Pitfalls: stale max changes rounding and must stay within quality envelope; source stale-max design lost and RTX 5090 saw no change; no FP8-P on gfx11; overflow threshold must be safe for FP32/BF16 accumulation.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/attention/qwen4_exp_qsa.hip`; `hipengine/kernels/hip_gfx1100/attention/paged_attn_decode.hip`; `hipengine/kernels/hip_gfx1100/attention/dense_flash_prefill.hip`
- **Corpus source:** `~/inference-optimization/techniques/numerics/lazy-online-softmax-rescaling.md`

#### offload-memory

#### `phase-aliased-vram-lending` — Lend decode-only weights' VRAM to prefill buffers (P3, confidence: medium)

- **Applies to:** gfx1100 24 GB capacity / multimodal and prefill-heavy serving
- **Why / evidence:** hipEngine keeps decode-only weights (output head, MTP/draft, and Qwen4Exp vision weights) resident while prefill buffers are sized by a ladder; on small-VRAM gfx1100 the source shows lending decode-only weight VRAM to prefill can enlarge chunks substantially (4x on 8 GB cards). It is a real capacity mechanism but adds unload/reload cost (~0.6-0.75 s per prompt) and must not break graph addresses or concurrent requests.
- **Revisit plan:** Only worth testing on a VRAM-tight gfx1100 configuration where the prefill chunk ladder is capacity-limited; first measure prefill chunk size, reload cost, and graph invalidation on a 24 GB card. Keep resident weights as default for gfx1151/48 GB and require explicit request/phase ownership so concurrent requests cannot race the reload.
- **hipEngine pointers:** `hipengine/generation/qwen4_exp_gguf.py:320-400,1967-2035`; `hipengine/generation/qwen35_gguf.py:2420-2595`; `hipengine/runtime/qwen4_exp_vision.py`; `docs/reference/OOM.md`
- **Corpus source:** `~/inference-optimization/techniques/offload-memory/phase-aliased-vram-lending.md`

#### `pinned-staging-for-per-token-h2d-inputs` — Pinned staging buffers for per-token host-to-device inputs (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 GGUF token/embedding/PLE per-step uploads
- **Why / evidence:** hipEngine already has pinned PLE staging and async H2D helpers (and Inkling pinned activation slots), but several Qwen35 paths still call synchronous copy_host_array_to_device from pageable NumPy arrays (token arrays, host Q8_0 embedding rows), which can drain queued GPU work. The technique is a targeted audit to move remaining per-step host inputs onto preallocated pinned/async buffers.
- **Revisit plan:** First profile decode/prefill host waits on gfx1100/gfx1151 and identify every pageable synchronous H2D in the hot path (token ids, host embedding rows, PLE). Then convert only those to pinned ring buffers with stream-ordered copies and lifetime/event tests; keep synchronous copies where a host readback or graph capture requires them.
- **hipEngine pointers:** `hipengine/core/memory.py:151-225`; `hipengine/loading/qwen4_exp_materialize.py:843-930`; `hipengine/runtime/qwen35_gguf_runner.py:18040-18090,24438-24443`; `hipengine/loading/inkling2_activation_transfer.py`
- **Corpus source:** `~/inference-optimization/techniques/offload-memory/pinned-staging-for-per-token-h2d-inputs.md`

#### `vision-tower-in-host-ram-or-cpu` — Vision tower kept in host RAM, loaded lazily or run on CPU (P3, confidence: medium)

- **Applies to:** gfx1100 multimodal serving / text-only serving with optional vision
- **Why / evidence:** hipEngine already avoids loading a vision tower unless a vision_model path is passed, and Gemma 4/Muse Glimmer instantiate their vision runner lazily; however Qwen4Exp materializes vision weights at generator construction when a path is supplied, and no host-RAM staging or CPU vision path exists. The entry supports deferring or offloading the tower so text traffic does not give up KV/expert memory.
- **Revisit plan:** Start with Qwen4Exp: defer vision weight materialization until the first image request (or host-stage it) and verify text-only memory/startup improve without changing image behavior. CPU vision is a larger port and should be considered only if host-RAM streaming is insufficient.
- **hipEngine pointers:** `hipengine/generation/qwen4_exp_gguf.py:306-420`; `hipengine/generation/gemma4_gguf.py:254-330`; `hipengine/generation/muse_glimmer_gguf.py:473-490`; `hipengine/runtime/qwen4_exp_vision.py`
- **Corpus source:** `~/inference-optimization/techniques/offload-memory/vision-tower-in-host-ram-or-cpu.md`

#### prefill-batching

#### `prefill-tail-balanced-chunk-split` — Tail-balanced prefill chunk plan (equal chunks, runt rule, knee clause) (P3, confidence: medium)

- **Applies to:** Qwen4Exp/Qwen35 GGUF chunk planner on gfx1100/gfx1151
- **Why / evidence:** The source's equal-chunk tail plan (k=ceil(n/C), align-up to 256, runt rule, knee clause) gained +2.4-2.5% on a 2x MI50 layer-split host copy lane; hipEngine's Qwen4Exp `prefill_chunk_grid` only borrows 512 rows from the penultimate chunk to avoid a short final wide-attention tail, and Qwen35 GGUF packs rows per slot. A general equal-chunk/runt planner is absent, and on single-GPU resident weights more chunks can raise weight traffic, so the first step is measurement.
- **Revisit plan:** First measure the chunk-size/tail curve on gfx1100 W7900 for Qwen4Exp prefill (3K-8K prompts, 4K cap) and count weight reads per token; only if short tails cost >2% add equal-chunk alignment (256/512) plus the runt rule to `prefill_chunk_limit`/`prefill_chunk_grid`, keeping the existing 512-row attention borrow. Gate bit-exact logits and long-prompt/attention alignment; pitfalls: more chunks increase resident weight traffic on a single GPU, and the source's plateau came from a host copy lane, so keep the current plan if the curve is flat. Generalizes to the prefill planner for all models/backends.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_runner.py`; `hipengine/generation/qwen4_exp_gguf.py`; `docs/reference/PREFILL.md`
- **Corpus source:** `~/inference-optimization/techniques/prefill-batching/prefill-tail-balanced-chunk-split.md`

#### quant-weights

#### `dense-4bit-fp16-scale-per-16` — 4-bit dense weights with an fp16 scale per 16 (vmoe layout) (P3, confidence: low)

- **Applies to:** gfx1151 Qwen4Exp dense projections; gfx1100 large-memory dense
- **Why / evidence:** A 4-bit dense projection format with one FP16 scale per 16 could cut dense decode bytes where Q8_0 dense weights dominate, and hipEngine has the quality gates to test it. It is a new weight layout plus load-time requantization; existing Q4_0/Q4_1/Q4_K dense paths do not use the 16-wide fp16 scale layout.
- **Revisit plan:** Prototype one Qwen4Exp dense projection (Q8_0 dense currently) requantized to symmetric 4-bit with an FP16 scale per 16, implement a register-dequant GEMV/WMMA tile, and gate bit-identical operator vs float64 plus model KL/NLL. Watch dense-4bit quality and decode ALU cost; do not change production default without end-to-end A/B.
- **hipEngine pointers:** `docs/reference/QUANTS.md`; `docs/KERNELS.md:329-340`; `docs/model-cards/MODEL-QWEN4-35B-A3B.md`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/dense-4bit-fp16-scale-per-16.md`

#### `fp8-block-scaled-projection-exact-order-gemv` — FP8 block-scaled projection weights with an order-preserving GEMV (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Hy4 Engram or other FP16 projection
- **Why / evidence:** Storing a weight-bound projection as E4M3 with per-block power-of-two scales and an exact-order GEMV halves its read bytes without changing output order. hipEngine expands F8 safetensors weights to BF16 and has no weight-only FP8 GEMV; the exact-order constraint makes this a safe arithmetic experiment for a memory-bound projection.
- **Revisit plan:** Identify a weight-bound FP16/F32 projection (Hy4 Engram/indexer or another dense projection), store it as E4M3 with block scales, and implement an exact-order GEMV matching the current lane/column/product order. Gate bit-identical output vs current route and decode A/B; do not apply to prefill without a large-batch path.
- **hipEngine pointers:** `docs/MODELS.md:67-69`; `docs/KERNELS.md:179`; `docs/reference/HY4-PERFORMANCE-GAP.md:227`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/fp8-block-scaled-projection-exact-order-gemv.md`

#### `ggml-iq-codebook-expert-kernels` — ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 GGUF IQ low-bit experts
- **Why / evidence:** hipEngine has native LDS-grid IQ decode for IQ3_XXS/IQ4_XS/IQ2_XS, but QUANTS.md lists IQ1_S, IQ1_M, IQ2_XXS, IQ2_S and IQ3_S as layout-only/CPU-dequant. Porting the same LDS-grid decode pattern would unlock those published low-bit GGUF expert types under the capability-only gate.
- **Revisit plan:** Start with IQ3_S or IQ2_XXS: add the grid/sign tables as generated statics with closed-form tests, implement the LDS-grid selected-expert decode tile following gguf_iq_dense.hip, and validate against CPU dequant plus operator/model quality. IQ1/IQ2_XXS are low-bit quality tiers; check decode ALU cost before production admission.
- **hipEngine pointers:** `docs/reference/QUANTS.md:76-96`; `docs/KERNELS.md:278`; `hipengine/kernels/hip_gfx1100/quant/gguf_iq_dense.hip`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/ggml-iq-codebook-expert-kernels.md`

#### `hadamard-128-expert-rotation` — 128-block Hadamard rotation of routed experts with online activation rotation (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 low-bit MoE expert quality
- **Why / evidence:** Rotating routed-expert weights and activations spreads outliers and improved KL at equal bits in the source. hipEngine does not rotate experts; this is a quality lever for low-bit experts but needs rotated/requantized checkpoints or load-time requantization plus online FWHT, so it is a larger research step than a kernel swap.
- **Revisit plan:** Offline experiment first: rotate one Qwen4Exp/Qwen3.8 expert matrix with 128-wide FWHT, requantize to Q4_K or T16, and measure operator error and model KL/top-1 against the unrotated quant. Only implement load-time rotation plus fused activation FWHT if quality gain clears the gate and prefill/decode A/B is positive.
- **hipEngine pointers:** `docs/EXECUTION-PROFILES.md`; `docs/reference/QUANTS.md`; `docs/KERNELS.md:331-340`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/hadamard-128-expert-rotation.md`

#### `lossless-6bit-nvfp4-block-scales` — Lossless 6-bit NVFP4 block scales (SC6) (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 NVFP4 Inkling experts
- **Why / evidence:** Inkling NVFP4 experts use E4M3 block scales; a range-checked 6-bit scale offset saves 25% of scale bytes losslessly and rebuilds the scale with the same arithmetic. The source measured only small gains (+0.1-0.17%) and composed bundles failed its 0.30% floor, so priority is low.
- **Revisit plan:** Measure the NVFP4 scale-byte share on Inkling decode first; if nontrivial, add a range-checked 6-bit scale encoding at load and rebuild in the existing kernel, gated bit-identical against raw E4M3 scales and end-to-end paired A/B. Do not add the format if the scale bytes are below measurement noise.
- **hipEngine pointers:** `docs/KERNELS.md:249-251`; `hipengine/kernels/hip_gfx1100/quant/gguf_nvfp4_gemv.hip`; `benchmarks/EXPERIMENTS.md:263-265`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/lossless-6bit-nvfp4-block-scales.md`

#### `qad-fractional-q4-g256-w4a8-unpack` — Meta QAD FRAC_Q4_G256 W4A8 unpack with precomputed group-256 activation sums (P3, confidence: low)

- **Applies to:** gfx1151 int8-WMMA Q4_K/Q4_1 prefill
- **Why / evidence:** The portable mechanism is cheap 4-bit nibble unpack plus a fused per-group activation sum for asymmetric zero-point handling on int8 WMMA. hipEngine has int8 WMMA/iu8 prefill paths for Q4_K/Q5_1, but the QAD format itself is not loaded; adapting the activation-sum trick to existing Q4_K/Q4_1 could be tested without adding a format.
- **Revisit plan:** Prototype the fused per-group-256 activation-sum zero-point term in an existing Q4_K/Q4_1 iu8 WMMA selected-prefill kernel and compare against the current exact route. Gate operator accuracy (W4A8 changes arithmetic) and model quality; keep the strict path as fallback and do not add a QAD loader unless a target checkpoint needs it.
- **hipEngine pointers:** `docs/KERNELS.md:312`; `docs/KERNELS.md:287`; `hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_selected_prefill.hip`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/qad-fractional-q4-g256-w4a8-unpack.md`

#### `selective-bf16-shadow-copies` — Selective BF16 shadow copies of quantized weights for large batches (P3, confidence: low)

- **Applies to:** gfx1151 large-memory / large-batch prefill
- **Why / evidence:** Keeping a persistent BF16 copy of selected projections and routing large batches to BF16 WMMA/BLAS could beat quantized prefill kernels on gfx1151's large unified memory. hipEngine currently uses native quantized WMMA prefill and on-demand dequant+F16 staging; it has no persistent shadow-copy policy, and memory residency must be justified by a measured A/B.
- **Revisit plan:** Measure one large prefill projection (Q4_K/Q6_K/Q8_0) with native WMMA vs a persistent BF16 copy plus BF16 WMMA/rocBLAS at rows 512-4096. Gate memory ownership/duplication and end-to-end prefill A/B; only add copies for projections that win at large rows.
- **hipEngine pointers:** `docs/KERNELS.md:325-340`; `docs/KERNELS.md:293`; `docs/reference/GGUF.md:1248-1250`
- **Corpus source:** `~/inference-optimization/techniques/quant-weights/selective-bf16-shadow-copies.md`

#### sampling

#### `host-sampler-candidate-truncation` — Host sampler candidate truncation (partial selection, logits within 30 T-scaled units of max, one copy per step) (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 host-sampler fallback rows
- **Why / evidence:** hipEngine's host fallback already uses adaptive partial selection for top-p-only rows, and native GPU sampling avoids full-vocab D2H for supported rows, but host fallback for top-k/constrained/logprob shapes still sorts full vocabulary and copies rows separately. The source's threshold-30 truncation is approximate and cannot be used where exact top-p/logprob semantics are required.
- **Revisit plan:** Profile the remaining host-sampler fallback shapes and implement exact partial selection (argpartition/select) for top-k and nucleus candidates plus batched per-step D2H copies. Keep the threshold-based prune behind a proof that omitted mass cannot affect requested logprobs or retained support; gate fixed-seed and boundary fixtures against the current host sampler.
- **hipEngine pointers:** `hipengine/generation/sampling.py:1240-1335`; `hipengine/generation/sampling.py:1787-1815`; `docs/reference/SAMPLING.md:78-85`
- **Corpus source:** `~/inference-optimization/techniques/sampling/host-sampler-candidate-truncation.md`

#### `sort-free-small-k-topk-multiblock-softmax` — Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 native bounded top-k sampler
- **Why / evidence:** hipEngine has a native bounded `top_k <= 64` sampler, but each row uses one block with per-thread insertion arrays and a serial merge by thread 0 over blockDim*top_k candidates. The source's two-pass multi-block top-K (local K rounds then one merge block) could lower latency at 248K vocabulary while preserving the small-k retained-set semantics.
- **Revisit plan:** Benchmark the existing bounded top-k kernel at realistic vocab sizes and top_k values; if measurable, implement the multi-block local-top-K plus single merge block and compare exact retained IDs/probabilities, lower-id ties, top_logprobs, and fixed-seed draws against the current kernel. Keep one-block path for small vocab or if launch/scratch overhead loses.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/sampling/sampler.hip:100-260`; `docs/reference/SAMPLING.md:199-210`; `docs/reference/SAMPLING.md:236-238`
- **Corpus source:** `~/inference-optimization/techniques/sampling/sort-free-small-k-topk-multiblock-softmax.md`

#### serving-system

#### `bounded-staging-weight-loader-low-ram` — Stream checkpoint weights through a bounded staging window on low-RAM hosts (Run:ai streamer in vLLM) (P3, confidence: medium)

- **Applies to:** large GGUF/safetensors loading on 16-32GB hosts
- **Why / evidence:** hipEngine uses mmap/NumPy memmap and chunked pinned uploads (Inkling), but has no explicit memory_limit staging window; the source's 16GB-host OOM shows the risk when page-cache reclaim cannot keep up, and hipEngine's mmap path bets on reclaim. This is a plausible narrow loader improvement for low-RAM hosts, not a primary unified-memory target.
- **Revisit plan:** Measure peak RSS/page-cache pressure while loading the largest supported GGUF on a 16-32GB host; if mmap reclaim thrashes, add a bounded pinned staging window (cap >= largest tensor) or O_DIRECT chunked loader. Preserve mmap fast path and lazy PLE; pitfalls: extra copy, pinned memory cap, largest single tensor (embedding) cannot be split below tensor granularity.
- **hipEngine pointers:** `hipengine/loading/gguf.py`; `hipengine/loading/inkling2_gguf_device.py`; `hipengine/loading/qwen4_exp_materialize.py`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/bounded-staging-weight-loader-low-ram.md`

#### `chat-prompt-token-cache` — Per-piece token-id LRU cache for chat prompt encoding (P3, confidence: medium)

- **Applies to:** server multi-turn chat encoding
- **Why / evidence:** hipEngine re-renders and re-encodes the full chat prompt on every request; Nemochonk has a per-piece encode LRU (`_encode_piece_cached`) and the server publishes `tokenize_ms`, but Qwen/Gemma/Hy4/Muse GGUF tokenizers do not cache per-piece ids, so long conversations re-encode all earlier text. The source cut ~80K-token later-turn encoding 91→2.2 ms; worth measuring on hipEngine's Rust tokenizers.
- **Revisit plan:** Measure server `tokenize_ms` on long multi-turn chats per model; if encode exceeds a few ms, add a bounded per-tokenizer LRU keyed on exact text pieces and encode only new pieces in one call, preserving exact ids. Pitfalls: special-token handling must be identical to full encode, cache bounded by tokenizer identity, thread-safety, prefix-cache token exactness.
- **hipEngine pointers:** `hipengine/server/api.py`; `hipengine/tokenization/nemochonk.py`; `hipengine/tokenization/gguf.py`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/chat-prompt-token-cache.md`

#### `dense-weight-edit-overlay-gguf` — Weight-edit overlay GGUF carrying only changed dense tensors (P3, confidence: medium)

- **Applies to:** GGUF loader / weight-edit variants
- **Why / evidence:** hipEngine has no overlay loader; shipping an abliterated or LoRA-merged dense weight edit currently requires re-exporting/re-quantizing the full GGUF. The source's 1.5-2.7GB Q8_0 overlay over a 252GB base has zero runtime cost and would let one backbone serve edited variants; hipEngine's loader is tensor-name keyed and could accept an overlay GGUF.
- **Revisit plan:** Prototype loading a small overlay GGUF whose tensor table maps onto base tensor names for dense slots, with a capability check on shape/quant and no model-identity gate; keep base experts untouched and preserve prefix-cache invalidation when active weights change. First step: verify overlay tensor mapping and byte-exact load on a synthetic base+overlay; pitfalls: layout compatibility, memory ownership, model-quality gate.
- **hipEngine pointers:** `hipengine/loading/gguf.py`; `hipengine/generation/qwen4_exp_gguf.py`; `docs/reference/GGUF.md`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/dense-weight-edit-overlay-gguf.md`

#### `direct-io-parallel-pread-pinned-staging-loader` — O_DIRECT / parallel pread weight loading into pinned staging buffers (no mmap) (P3, confidence: medium)

- **Applies to:** large-model host loading
- **Why / evidence:** hipEngine loads via mmap/memmap and chunked pinned copies; it has no O_DIRECT parallel-pread loader. The source measured expert load 130→67s on a 157GB host with a 236GB model and 27B Q4_K_M 24.7→1.9s from page cache, so a parallel pread path could help large cold loads, but it is an optimization of local loading, not serving-path math.
- **Revisit plan:** Measure cold-load wall and page-fault rate for the largest GGUF on gfx1151/gfx1100 hosts; if mmap faulting dominates, prototype parallel pread (O_DIRECT when model > free RAM) into pinned staging feeding H2D. Pitfalls: alignment, bounded staging memory, preserving zero-copy/lazy PLE, validating every tensor byte-exact.
- **hipEngine pointers:** `hipengine/loading/gguf.py`; `hipengine/loading/laguna_gguf_materialize.py`; `hipengine/loading/inkling2_gguf_device.py`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/direct-io-parallel-pread-pinned-staging-loader.md`

#### `kv-state-forking-parallel-lanes` — Multi-hole infill and parallel lanes by forking KV and recurrent state (DankAttn /v1/infill, /v1/parallel) (P3, confidence: low)

- **Applies to:** Qwen4-35B-A3B infill/parallel editing
- **Why / evidence:** hipEngine has radix prefix snapshots and session continuation but no API to fork KV + recurrent (GDN) + MTP state into K parallel lanes for multi-hole infill/editing; the source itself is unmeasured and was only a reference for q4x. The mechanism could serve coding-agent multi-edit workloads, but requires state cloning for every hybrid component.
- **Revisit plan:** Assess whether Qwen4-35B-A3B's GDN/PLE/MTP state and KV pages can be snapshotted and forked into K independent lanes under KVLiveSpans ownership; prototype a 2-lane edit batch on a fixed fixture and compare with K serial requests. Pitfalls: deep state copies, KV refcounts/eviction, MTP checkpoint capture, memory cap; gate on exactness and task quality.
- **hipEngine pointers:** `hipengine/kvcache/backend_prefix.py`; `hipengine/kvcache/radix.py`; `hipengine/server/chat_sessions.py`; `hipengine/server/api.py`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/kv-state-forking-parallel-lanes.md`

#### `tokenizer-build-concurrent-with-load` — Build tokenizer and grammar tables concurrently with weight loading (P3, confidence: medium)

- **Applies to:** server startup
- **Why / evidence:** hipEngine constructs tokenizers lazily on first access and may build them while the model loads or at first request, but there is no explicit concurrent tokenizer/grammar build with weight loading; the source removed ~1s of serial CPU startup on MI325X. Worth measuring only if hipEngine startup shows serial tokenizer/grammar time.
- **Revisit plan:** Measure startup breakdown (`engine_create`, tokenizer build, grammar/structured-output table build) on gfx1151/gfx1100; if tokenizer/grammar build is >0.5s and independent of GPU weight load, build it in a worker thread and join before serving. Pitfalls: GGUF reader file handles, thread safety, no GPU calls in tokenizer thread, lazy-load semantics.
- **hipEngine pointers:** `hipengine/llm.py`; `hipengine/tokenization/gguf.py`; `hipengine/generation/grammar.py`; `hipengine/server/api.py`
- **Corpus source:** `~/inference-optimization/techniques/serving-system/tokenizer-build-concurrent-with-load.md`

#### speculative

#### `burst-edit-predicted-outputs` — BurstEdit: predicted-output burst drafting for edits (P3, confidence: low)

- **Applies to:** Agentic edit/JSON workloads at the serving layer; any target model
- **Why / evidence:** The source drafts long bursts copied from OpenAI prediction buffers and a 3-gram history index, keeps a warm forward cursor across edit hunks, sizes bursts with AIMD, and verifies up to 128 tokens (4-edit avg +10.7%, M5 multi-hunk edit +56.5%). hipEngine has request-local PromptLookup (3-token key, max match 64) but no prediction-buffer source, edit cursor, AIMD burst sizing, or verify widths above 8, so the mechanism is not implemented.
- **Revisit plan:** Serving-layer mechanism that is model-agnostic but workload-specific (edit workloads with an external prediction buffer); needs wide verify rows before it can match the source. First prototype a prediction-buffer burst source feeding PromptLookup-like proposals and measure hit/acceptance on edit/JSON workloads; only add a capability-gated wide verify (>8 rows) if acceptance justifies its row cost. Pitfalls: verify cost scales per row, source greenfield control lost -2.6%, and the prediction buffer is absent in ordinary chat.
- **hipEngine pointers:** `hipengine/speculative/prompt_lookup.py`; `hipengine/generation/qwen4_exp_mtp.py`; `hipengine/generation/qwen4_exp_serving_mixed.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/burst-edit-predicted-outputs.md`

#### `constant-b-adaptive-two-branch-tree-recurrent-replay` — Constant-B adaptive 2-branch speculative tree with NoPE and SMEM recurrent-state replay (P3, confidence: low)

- **Applies to:** NemoChonk/Mistral 5 GDP + DSA hybrid recurrent MTP; other NoPE/recurrent families
- **Why / evidence:** The source replaces the tail draft d2 in a fixed M=4 verify batch with the step-0 runner-up when the top-2 logit margin is below a tuned threshold, requiring a NoPE slot, a one-line causal mask, and conv1d/L2-hot recurrent-state replay; it gained +4.4% to +6.2% on M5 Ultra with bit-exact parity vs M=1. hipEngine's NemoChonk supports Mistral 5 GDP + MTP (batched verify up to 8 rows, adaptive depth, GDP snapshots) but has no tree/branch row or branch-state replay, and DFlash/MTP providers verify chains only.
- **Revisit plan:** Model-family-specific to NoPE + hybrid recurrent MTP targets (Mistral 5/NemoChonk GDP) but generalizes to any NoPE recurrent model with branch-state replay; it is not a general DFlash/attention mechanism. First add a 2-branch fixed-width tree row (runner-up at the last slot when margin is low) on NemoChonk MTP verify with conv/GDP state snapshot/replay for branch commit, then verify bit-exact parity vs serial M=1 and measure threshold gain. Pitfalls: requires tree verify support (currently PARO-only), state replay correctness on branch commit, and per-model threshold tuning.
- **hipEngine pointers:** `hipengine/generation/nemochonk.py`; `hipengine/runtime/nemochonk_device.py`; `hipengine/speculative/generic.py`; `hipengine/runtime/qwen35_paro_runner.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/constant-b-adaptive-two-branch-tree-recurrent-replay.md`

#### `cross-request-suffix-decoding` — SuffixDecoding: cross-request suffix tree of prior outputs (P3, confidence: low)

- **Applies to:** Repetitive agent/extraction serving traffic; framework-level cache with explicit tenant scope
- **Why / evidence:** The source keeps a global suffix tree over previous outputs (keyed by adapter or eval job) beside the per-request prompt index, scales draft length with match length and uses the suffix draft only when its score beats the model drafter; Muse serving found the related lookup hybrid worth only ~1% and parked it. hipEngine's PromptLookup and NgramMod are deliberately request-local to prevent cross-tenant leakage and batch-order dependence, so no cross-request suffix cache exists.
- **Revisit plan:** Framework/serving-layer mechanism that can generalize across models but is inherently isolation-sensitive; it should only exist as an explicitly scoped per-adapter/per-eval-job cache, never global cross-tenant state. First measure potential hit rate/acceptance on repetitive agent/extraction traffic for Qwen4Exp/Muse Glimmer with a scoped suffix tree and compare against PromptLookup; require strict eviction/isolation and output equivalence. Pitfalls: source gain ~1% on Muse serving, tenant leakage/order dependence, and cache memory growth; likely rejected if it cannot beat request-local lookup.
- **hipEngine pointers:** `hipengine/speculative/prompt_lookup.py`; `hipengine/speculative/ngram_mod.py`; `hipengine/kvcache/radix.py`; `docs/reference/CONCURRENCY2.md`
- **Corpus source:** `~/inference-optimization/techniques/speculative/cross-request-suffix-decoding.md`

#### `cuda-graph-draft-loop` — CUDA-graph the draft model / MTP draft loop (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer DFlash and Qwen4 DFlash2 eager drafter loops; native proposal graph
- **Why / evidence:** The source graphs the whole drafter (draft layers, head, top-k, candidate selector, draft KV ingest) with device-side parameter blocks and coalesced D2H (M=6 step 12.56->11.98 ms, +11.5% tok/s; DFlash2 M=8 step 15.34->14.41 ms). hipEngine has shared graph-stage ownership (speculative/graph_stage.py), native B1/B2 NextN proposal graphs (speculative/native_cycle_graph.py) and N3P proposal graphs, but NATIVE_SPEC_CYCLE.md lists DFlash proposal/hidden/KV commit as open, and Muse Glimmer DFlash/DFlash2 native drafter loops remain host-driven with full-logit D2H; hipEngine rejected Qwen4-35B-A3B draft-graph extensions (EXPERIMENTS 2026-12-17) and NemoChonk graph capture was neutral (2026-12-18).
- **Revisit plan:** Framework-level mechanism that generalizes to any drafter provider through the shared graph-stage/native-cycle ABI, but prior hipEngine graph-draft experiments on Qwen4/NemoChonk were neutral or slower, so target only host-sync-bound drafter loops. First profile Muse Glimmer DFlash draft block + selector + context inject host/launch overhead; if exposed, capture the drafter (layers+head+top-k/selector+KV ingest) as one HIP graph with device inputs and one pinned D2H, starting on Muse Glimmer DFlash. Pitfalls: prior graph rejections (Qwen4 draft graph, NemoChonk capture), graph bucket memory, and dynamic draft length/shape capture.
- **hipEngine pointers:** `hipengine/speculative/graph_stage.py`; `hipengine/speculative/native_cycle_graph.py`; `hipengine/speculative/dflash2_native.py`; `hipengine/runtime/muse_glimmer_dflash.py`; `docs/reference/NATIVE_SPEC_CYCLE.md`; `benchmarks/EXPERIMENTS.md 2026-12-17 MTP draft graph rows`
- **Corpus source:** `~/inference-optimization/techniques/speculative/cuda-graph-draft-loop.md`

#### `in-graph-verify-truncation-moe-masking` — Adaptive verify truncation inside a fixed-width CUDA graph via MoE routing masking (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Qwen4-35B-A3B/Qwen4Exp MoE verify graphs
- **Why / evidence:** The source computes surviving draft rows on device and has the fixed-width verify graph make cut rows copy the last kept row's expert ids so MoE dedup skips their expert loads while shapes and graph stay fixed (tau 0.12 on Qwen4-35B-A3B cut unique experts ~48->~18-24 with no acceptance drop; Muse estimated +1.5%). hipEngine Qwen4Exp/DFlash2 MoE verify graphs have fixed row buckets and adaptive_depth only changes depth across cycles, not within a fixed graph; no routing-mask truncation exists.
- **Revisit plan:** Applicable to MoE verify graphs with expert dedup (Qwen4Exp/Qwen4-35B-A3B) and generalizable across MoE providers, but only where a fixed-width graph cannot change depth per cycle; it is not applicable to dense models. First compute cumulative draft confidence on device for a Qwen4-35B-A3B MoE verify graph and mask cut rows' expert ids to the last kept row in verify-map construction; measure unique-expert count, step time and acceptance parity. Pitfalls: hipEngine already adapts depth per cycle, and cumulative-probability early-stop policies were rejected on Qwen4-35B-A3B (EXPERIMENTS 2026-12-17), so isolate the fixed-width graph benefit.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_runner.py`; `hipengine/runtime/qwen4_exp_mixed_target.py`; `hipengine/generation/qwen4_exp_mtp_stages.py`; `hipengine/generation/qwen4_exp_serving_mtp.py`; `benchmarks/EXPERIMENTS.md 2026-12-17 MTP depth rows`
- **Corpus source:** `~/inference-optimization/techniques/speculative/in-graph-verify-truncation-moe-masking.md`

#### `metal-single-cb-gpu-chained-mtp` — Single-command-buffer fused ReplaySSM commit, MTP KV ingest, and GPU-chained drafting with online-softmax confidence on Metal (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 host-sync-bound MTP/DFlash routes; single-submission fusion
- **Why / evidence:** The source fuses ReplaySSM commit, MTP KV ingest of accepted tokens, target-hidden slot copy, K-step chained MTP drafting and GPU online-softmax confidence into one Metal command buffer, cutting 3-6 CPU/GPU sync round-trips per verify step to 1 (Nano-95B 162.1/186.8 tok/s, Flash-422B 89.8 tok/s). The Metal APIs are not portable, but the single-submission fusion has a HIP analogue in native_cycle_graph/graph_stage; hipEngine has device commit/cursor capture for PARO and target+accept graphs, but proposal plus DFlash hidden/KV commit remain open and Muse Glimmer/Qwen4Exp MTP loops are host-driven.
- **Revisit plan:** Mechanism is portable to HIP graphs/native-cycle but the source's Metal commandBuffer/residency APIs are not; it generalizes to host-sync-bound providers (Muse Glimmer DFlash, Qwen4Exp MTP) rather than one model. First prototype on Muse Glimmer DFlash or Qwen4Exp MTP a single HIP graph combining accepted-state commit, MTP KV ingest and chained draft with device-side top-1 confidence; measure host round-trips and output parity. Pitfalls: Metal-only APIs, hipEngine graph-draft rejections on Qwen4-35B-A3B (EXPERIMENTS 2026-12-17), and online-softmax confidence must preserve the target-corrected output.
- **hipEngine pointers:** `hipengine/speculative/native_cycle_graph.py`; `hipengine/speculative/graph_stage.py`; `hipengine/runtime/qwen35_paro_runner.py`; `hipengine/generation/muse_glimmer_dflash.py`; `hipengine/generation/qwen4_exp_mtp.py`; `docs/reference/NATIVE_SPEC_CYCLE.md`
- **Corpus source:** `~/inference-optimization/techniques/speculative/metal-single-cb-gpu-chained-mtp.md`

#### `mixed-verify-prefill-step` — Mixed step: speculative verify rows and prefill chunks in one forward (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Qwen4Exp mixed serving scheduler
- **Why / evidence:** The source Volta ships one target forward whose rows hold every decoding session's full verify width plus prompt chunks of still-prefilling sessions (93/72/39 tok/s per stream at 1/8/32 streams), while Muse rejected prefill-beside-decode (verify cycle stretched 3.7-4.9x against a 1.5x limit) and only priced the verify-merged form. hipEngine's Qwen4ExpMixedTargetPass already shares one target pass across AR peers and MTP chains (runtime/qwen4_exp_mixed_layout.py, qwen4_exp_serving_mixed.py) but not prefill chunks.
- **Revisit plan:** Generalizes at the serving/scheduler layer for models that share a target executor (Qwen4Exp mixed pass), not one model, but the source's Muse kills make it a cautious exploratory path. First extend the Qwen4Exp mixed layout to admit prefill chunk rows alongside verify rows for one scheduler step and profile verify-cycle stretch, prefix cache effects and wall time; only pursue if the verify-merged form keeps the decode cycle within ~1.5x and improves geomean. Pitfalls: source prefill-beside-decode stretched cycles 3.7-4.9x, high transaction/rollback complexity, and KV/state ownership across prefill and decode rows.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_mixed_layout.py`; `hipengine/runtime/qwen4_exp_mixed_target.py`; `hipengine/generation/qwen4_exp_serving_mixed.py`; `hipengine/generation/engine_loop.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/mixed-verify-prefill-step.md`

#### `overlapped-side-stream-dflash-context-commit` — Overlapped side-stream DFlash-2 context commit inside the M=16 verify CUDA graph (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer 1.5 DFlash/DFlash2 verify cycle
- **Why / evidence:** The source captures DFlash-2's context projection (fc + hidden_norm + 5-layer K/V ring write) on a side stream inside the M=16 verify CUDA graph immediately after the last tapped layer, hiding ~0.8 ms behind target layers 49-51 and lm_head (0.80->0.00 ms on trunk accept, 0.25 ms amortized on tree branches). hipEngine's Muse Glimmer DFlash injects context serially on the host (runtime/muse_glimmer_dflash.py inject/truncate), and docs/ROOFLINE.md section 12.12 measured zero overlapping kernel intervals for multi-queue overlap on gfx1151, so the benefit must be profiled before building.
- **Revisit plan:** DFlash-specific mechanism that generalizes to any DFlash/DFlash2 drafter whose context commit is exposed after the last target tap (Muse Glimmer, Qwen4 DFlash2); it is not applicable to chain MTP. First profile context commit wall on Muse Glimmer DFlash at long context and check whether the target verify graph exists; if exposed, fork/join a HIP side stream inside the verify graph for the tap projection/KV write after the last tap. Pitfalls: gfx11 multi-stream overlap showed zero overlap on gfx1151, graph stream fork/join capture semantics, and skipping commits for prefill chunks more than the window from prompt end.
- **hipEngine pointers:** `hipengine/runtime/muse_glimmer_dflash.py`; `hipengine/speculative/dflash_context.py`; `docs/ROOFLINE.md`
- **Corpus source:** `~/inference-optimization/techniques/speculative/overlapped-side-stream-dflash-context-commit.md`

#### `reanchor-drafts-from-rejected-rows` — ReAnchor extra draft blocks from rejected verify rows (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer 1.5 DFlash2 and Qwen4 DFlash2
- **Why / evidence:** The source keeps the drafter K/V that the verify step already projected for rejected rows and runs one or two extra block-drafter passes anchored at the target's argmax on those rows, splicing continuations into the chain or tree candidates; it is training-free and lossless under greedy, planned for Muse serving at an estimated +0.25 to +0.7% geomean and never built. hipEngine's DFlash context cache (speculative/dflash_context.py, Muse Glimmer DFlash inject/truncate) projects accepted/root rows but does not retain or re-anchor rejected-row drafter KV.
- **Revisit plan:** DFlash/DFlash2-specific mechanism that generalizes across block-diffusion drafters (Muse Glimmer, Qwen4 DFlash2) but is a small estimated gain and depends on retaining rejected-row drafter KV. First measure how much drafter context projection/KV the verify step already produces for rejected rows and whether a reanchor pass can reuse it on Muse Glimmer DFlash2; gate on exact target-corrected greedy output and end-to-end gain above noise. Pitfalls: source estimated +0.25-0.7% geomean and was blocked on a rules ruling; extra drafter passes add 0.05-0.15 ms per cycle and could exceed the gain.
- **hipEngine pointers:** `hipengine/speculative/dflash_context.py`; `hipengine/generation/muse_glimmer_dflash.py`; `hipengine/generation/qwen4_dflash2.py`; `hipengine/speculative/dflash2_native.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/reanchor-drafts-from-rejected-rows.md`

#### `retrained-mtp-head-override` — Override the native MTP head with retrained multi-step-rollout weights (P3, confidence: low)

- **Applies to:** Qwen4-35B-A3B (and other checkpoint-MTP models) with external retrained MTP head weights
- **Why / evidence:** The source loads a newer multi-step-rollout-trained MTP head as a standalone ~463 MiB override file on top of an existing quantized checkpoint (fetched by HTTP Range, never re-downloading the backbone) and drafts with adaptive K=5 cumulative-confidence early stop; on 2x3090 Qwen4-35B-A3B it beat tuned DFlash2 275.1->319.2 tok/s averaged over four prompts. hipEngine loads the checkpoint's MTP head (runtime/qwen4_exp_mtp.py) and has no standalone MTP-head override loader; it also has no training pipeline to produce the weights.
- **Revisit plan:** Model-format/loader feature that generalizes to any checkpoint-MTP model with an external override head (Qwen4Exp, Qwen3.x MTP), but requires external retrained weights and must not gate on model identity. First add a capability-gated MTP head override loader (validate tensor shapes/quant/layout, no model-name/hash admission) for Qwen4-35B-A3B and measure acceptance with the existing adaptive depth before adding a K=5 confidence stop. Pitfalls: hipEngine rejected cumulative-probability early-stop variants on Qwen4-35B-A3B (EXPERIMENTS 2026-12-17), and the repo has no retraining pipeline so the override file must be supplied externally.
- **hipEngine pointers:** `hipengine/runtime/qwen4_exp_mtp.py`; `hipengine/generation/qwen4_exp_mtp.py`; `hipengine/speculative/adaptive_depth.py`; `docs/reference/MTP.md`
- **Corpus source:** `~/inference-optimization/techniques/speculative/retrained-mtp-head-override.md`

#### `verify-window-by-batch-size` — Verify block width chosen by running batch size (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Qwen4Exp DFlash2/NextN concurrent serving; Muse Glimmer DFlash single-request
- **Why / evidence:** The source swaps a 16-token DFlash verify block at exactly one running request and the stock 8-token block otherwise, via per-width draft/verify graph runners (+6-8% at 1 user, +1.5-2% geomean; static widths 6/10/12/16 all lost at 16/32 users). hipEngine has concurrency-cell depth policy (speculative/policy.py OfflineSpeculativeDepthPolicy, currently k=0 for Qwen3.8 P9) and NemoChonk width-aware adaptive depth (generation/nemochonk.py), but no DFlash verify-width swap by active batch size; Muse Glimmer DFlash serves one request with adaptive depth probes.
- **Revisit plan:** Generalizes across DFlash/NextN serving providers and the shared concurrency policy/planner, with c=1 wide bucket and c>1 stock width; NemoChonk width-aware adaptive depth is a precedent. First extend the policy/adaptive depth to select verify width by active concurrency (c=1 wider bucket vs c>1 stock 8) for Qwen4Exp DFlash2/NextN, with per-width graph buckets and KV memory budgeting; verify output equivalence and measure c=1..32. Pitfalls: source static width 16 lost at c16/c32 (0.943/0.961), so the swap must be dynamic; graph memory and bucket count grow with widths.
- **hipEngine pointers:** `hipengine/speculative/policy.py`; `hipengine/generation/nemochonk.py`; `hipengine/speculative/verify_graph.py`; `hipengine/generation/muse_glimmer_dflash.py`; `hipengine/generation/qwen4_exp_serving_mtp.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/verify-window-by-batch-size.md`

#### `vectorized-long-block-accept-kernel` — Vectorized prefix-reduction accept/bonus kernel for wide verify blocks (P3, confidence: high)

- **Applies to:** gfx1100/gfx1151 wide verify blocks >8 (future suffix/M=16/M=32 paths)
- **Why / evidence:** The source replaces the serial first-mismatch loop in the DFlash greedy accept/bonus kernel with one vector compare plus an integer min-reduction over mismatch positions for blocks wider than 8 (16-token one-request kernel 2.323->1.257 us, widths 16/32/64 improve 43.8-78.2%, <=8 control within 0.56%). hipEngine's dflash_accept.hip accepts chains with a per-request loop and supported DFlash chain depths are 2/4/8 (speculative/verify_graph.py), so the >8-block benefit is not realized until wide blocks are added.
- **Revisit plan:** Kernel-level mechanism that generalizes to any wide verify accept/bonus path (DFlash, suffix, M=16/32) but is conditional on introducing verify blocks >8; current hipEngine 2/4/8 chains already accept on device and the absolute gain is sub-2 us. When adding wide verify blocks, replace the accept loop in dflash_accept.hip with a vector compare + integer min-reduction while keeping the <=8 unrolled path, and gate on exact accept cases and graph replays. Pitfalls: only worth doing alongside a wide verify feature; serial loop is already negligible at <=8 rows.
- **hipEngine pointers:** `hipengine/kernels/hip_gfx1100/speculative/dflash_accept.hip`; `hipengine/kernels/hip_gfx1100/speculative/dflash_accept.py`; `hipengine/speculative/verify_graph.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/vectorized-long-block-accept-kernel.md`

#### `wide-m32-cuda-graphed-suffix-burst-edit-ze` — Confidence-gated wide M=32 CUDA-graphed SuffixDrafter verify under exact ZE / MZE (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 future suffix/burst edit path on Muse Glimmer 1.5 DFlash2
- **Why / evidence:** The source adds a dedicated M=32 graph verify path (BM=32 BN=64 single-weight-read INT8 MMA GEMM, 4-way split-KV attention, 2x16 fused top-k lm_head, overlapped context commit, exact ZE/MZE) for high-confidence SuffixDrafter bursts: M=32 44.80->37.53 ms/step vs 44.96 ms for 2x M=16, 791.4 tok/s pure lossless T=1.0 edit. hipEngine has no suffix drafter and no M=32 verify path (verify widths are 2-8 / block 16), so the mechanism is exploratory and depends on suffix drafting.
- **Revisit plan:** Inherently tied to a future wide (M=32) suffix/burst verify path and Muse Glimmer-class DFlash2 models; the single-weight-read M=32 WMMA GEMM and 4-way split-KV attention design can generalize to gfx11 wide verify if suffix drafting lands. Only pursue after suffix-automaton/burst drafting and confidence gating exist; then design a gfx11 M=32 verify graph with single-weight-read GEMM, split-KV attention and fused top-k head, budget graph memory, and gate on exact ZE/MZE distribution. Pitfalls: large kernel/graph effort, no suffix drafter in hipEngine, and the source gain is concentrated on pure copy-edit bursts.
- **hipEngine pointers:** `hipengine/speculative/verify_graph.py`; `hipengine/speculative/dflash2_native.py`; `hipengine/runtime/muse_glimmer_dflash.py`; `hipengine/kernels/hip_gfx1100/speculative/dflash_accept.hip`
- **Corpus source:** `~/inference-optimization/techniques/speculative/wide-m32-cuda-graphed-suffix-burst-edit-ze.md`

#### `zero-entropy-speculation-tree-verify` — Zero Entropy Speculation (ZE exact & MZE monotone) 16-node tree over DFlash-2 lattice (P3, confidence: medium)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer 1.5 DFlash2 sampled T=1.0 serving
- **Why / evidence:** The source replaces linear Leviathan rejection sampling with deterministic Exponential-Race (Gumbel-max) sampling keyed by (seed, position), builds a 16-node tree from the DFlash-2 15x16x16 bilinear Markov lattice, and verifies all 16 nodes in the same M=16 graph with zero extra verify FLOPs; on Muse Glimmer 1.5 T=1.0 it lifted decode 177.4->198.8 tok/s exact ZE (+12.6%) and 230.0 tok/s MZE (+31.0%). hipEngine has no ZE/MZE, Muse Glimmer DFlash is greedy-only (muse_glimmer_dflash.py rejects temperature>0), and tree providers advertise tree_supported False.
- **Revisit plan:** Model/format-specific to DFlash2 Markov-lattice drafters with sampled serving (Muse Glimmer 1.5 DFlash2 first, potentially Qwen4 DFlash2), and it depends on tree verification support. After token-tree/tree verify exists, implement deterministic Gumbel-max sampling keyed by (seed, position) and the 16-node lattice tree on Muse Glimmer DFlash2, verify exact distribution equality vs T=1.0 AR and same-seed determinism; pitfalls: sampled acceptance is currently unimplemented for Muse Glimmer (greedy_only), requires in-place KV/hidden compaction and ancestor-mask attention, and MZE is monotone approximation while ZE exact is the lossless target.
- **hipEngine pointers:** `hipengine/generation/muse_glimmer_dflash.py`; `hipengine/speculative/dflash2_native.py`; `hipengine/speculative/generic.py`; `hipengine/kernels/hip_gfx1100/speculative/sampled_accept.hip`; `hipengine/speculative/verify_graph.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/zero-entropy-speculation-tree-verify.md`

#### `zero-extra-row-in-row-branch-verify` — Zero-extra-row in-row branch verification with a Triton expected-gain gate (P3, confidence: low)

- **Applies to:** gfx1100/gfx1151 Muse Glimmer 1.5 DFlash2 / Qwen4 DFlash2 fixed-width verify
- **Why / evidence:** The source trades the last two low-survival chain drafts for a 2-token rank-2 side branch inside the same fixed 8-row verify block, selected by a closed-form expected-gain gate over the drafter lattice; fused Triton gate/bookkeeping cut host overhead 5.2x and delivered +4.0%/+3.0%/+2.7%/+0.8% throughput at 1/4/16/32 users on H200. hipEngine has a generic tree metadata compiler (speculative/generic.py) and PARO verify_tree, but DFlash/MTP providers verify chains only and have no expected-gain branch gate.
- **Revisit plan:** DFlash2/lattice-specific branch mechanism that generalizes across block-diffusion drafters with top-k selector lattices, but depends on tree/branch verify support and only pays where extra verify rows are expensive. First implement the closed-form expected-gain gate over the DFlash2 selector lattice and a 2-token branch row inside fixed verify width for Muse Glimmer DFlash2/Qwen4 DFlash2; verify ancestor mask and chosen-path KV commit, and gate on exact greedy output. Pitfalls: source extra verify row cost +10.5% step time at 32 users, tree support currently PARO-only, and branch KV compaction complexity.
- **hipEngine pointers:** `hipengine/speculative/generic.py`; `hipengine/speculative/interfaces.py`; `hipengine/speculative/verify_graph.py`; `hipengine/generation/muse_glimmer_dflash.py`
- **Corpus source:** `~/inference-optimization/techniques/speculative/zero-extra-row-in-row-branch-verify.md`

## 5. Rejected and negative-evidence items

These rows are recorded so future sessions do not repeat them unchanged. The full reason and source file are in the companion JSON.

- `bf16-11bit-lossless-codec-escape-cliff` (gemm-gemv, confidence: high) — The source measured 1.2-1.35% escapes and +17-157% decode slowdowns, so 11-bit loses despite fewer bytes; hipEngine has no lossless BF16 codec and uses dense BF16/F16 paths directly. Source: `~/inference-optimization/techniques/gemm-gemv/bf16-11bit-lossless-codec-escape-cliff.md`.
- `q6k-single-dp4a-offset-fold` (gemm-gemv, confidence: high) — Source rejected this after interleaved A-B-B-A retest (1-2% slower despite sequential-looking 4-6% gain), showing the kernel was layout-bound not dp4a-count-bound. hipEngine Q6_K uses planar/T16/integer paths, so there is no offset-fold gap. Source: `~/inference-optimization/techniques/gemm-gemv/q6k-single-dp4a-offset-fold.md`.
- `tensor-cores-win-exact-gemv` (gemm-gemv, confidence: medium) — The source comparison depends on sm_90 lacking FFMA2/packed FP32 FMA and uses m16n8k16 swap-AB; gfx11 ROOFLINE explicitly rejects WMMA for c=1 decode (15/16 tile waste) and hipEngine uses vector/dot4/pack8 decode, with INT8 WMMA at the same peak as FP16. No issue-count win at c=1 is demonstrated on gfx11. Source: `~/inference-optimization/techniques/gemm-gemv/tensor-cores-win-exact-gemv.md`.
- `gpu-clock-locking-during-decode` (hardware-os, confidence: high) — The technique’s own dsx case found busy clocks were not limiting and did not lock; hipEngine’s guide explicitly lists “Tune clocks/governor first” as a rejected shortcut because performance/TuneD and governor changes were neutral or noisy in retained same-commit tests (RDNA3-TUNING-GUIDE.md §11, §9.3). Measure busy clocks/throttling under a same-commit control first; no clock-lock production change. Source: `~/inference-optimization/techniques/hardware-os/gpu-clock-locking-during-decode.md`.
- `hadamard-lloyd-max-3bit-kv-codec` (kv-cache, confidence: high) — hipEngine screened the Hadamard/group32 and KIVI-style low-bit KV family on W7900 and rejected native Hadamard/group32 production complexity after S2 KL failure, and docs/KVCACHE.md explicitly says not to add native group32/group64/mixed-cache or residual-window production complexity from those screens; HIGGS/TurboQuant-style low-bit codecs were deferred because 4-bit KV can be slower and less accurate than DMS FP8/INT8. A 3-bit Lloyd-Max centroid codec with a BF16 recent ring is in that rejected/deferred family and has no quality evidence against hipEngine's current models. Source: `~/inference-optimization/techniques/kv-cache/hadamard-lloyd-max-3bit-kv-codec.md`.
- `hadamard-q4-and-k8v4-kv-formats` (kv-cache, confidence: high) — Same low-bit Hadamard family already screened and rejected for native production in hipEngine: Hadamard group32 INT8 passed top-1 but failed S2 mean KL and no native group32/Hadamard kernel advanced; docs/KVCACHE.md defers HIGGS/TurboQuant-style 4-bit KV and says do not add residual-window/group32 production complexity. q4_0/K8V4 would add a new codec and attention dequant path with worse quality and no gfx11 speed evidence. Source: `~/inference-optimization/techniques/kv-cache/hadamard-q4-and-k8v4-kv-formats.md`.
- `kivi-asymmetric-2bit-kv-cache` (kv-cache, confidence: high) — hipEngine screened KIVI-style asymmetric INT8 KV and rejected it at S1 (higher mean KL than the baseline despite better top-1), and docs/KVCACHE.md says not to add residual-window production complexity from rejected screens; later low-bit research (HIGGS/TurboQuant/KVarN 4/2) was deferred because low-bit KV can be slower and worse quality than DMS INT8. KIVI-2 with a residual window is a more aggressive version of that rejected/deferred family. Source: `~/inference-optimization/techniques/kv-cache/kivi-asymmetric-2bit-kv-cache.md`.
- `kvarn-variance-normalized-kv` (kv-cache, confidence: high) — hipEngine ran a source-aligned KVarN-informed INT8 screen (Hadamard + eight-pass log-domain variance normalization + asymmetric INT8 tiles + 128-token BF16 sink) and it had worse mean KL than the baseline and no gate pass; docs/KVCACHE.md explicitly says the shipped 4-bit-key/2-bit-value preset is not implemented and later low-bit research is deferred. Native 4/2-bit KVarN would add a new codec/attention path in a rejected/deferred family with no hipEngine quality evidence. Source: `~/inference-optimization/techniques/kv-cache/kvarn-variance-normalized-kv.md`.
- `graph-stream-priority-launch-order` (launch-fusion, confidence: medium) — The source measured no effect from side-stream launch order or priority inside a captured graph on H200; hipEngine's stream-priority use is a cross-stream prefill lever (Laguna low-priority shared MoE stream), not intra-graph ordering, and side-stream split experiments in `benchmarks/EXPERIMENTS.md` were mostly rejected. Source: `~/inference-optimization/techniques/launch-fusion/graph-stream-priority-launch-order.md`.
- `hazy-paged-smem-megakernel` (launch-fusion, confidence: high) — Persistent per-SM instruction-list megakernel requires Hopper/Blackwell paged shared memory and lost to PDL chains (source: not built, grid-edge cost >=1.1 us vs ~0.65 us PDL); hipEngine's persistent whole-pass microbench and megakernel attempts were also no-go (`MEGAKERNEL.md` §10). Source: `~/inference-optimization/techniques/launch-fusion/hazy-paged-smem-megakernel.md`.
- `in-house-persistent-megakernel-attempts` (launch-fusion, confidence: high) — hipEngine ran the same experiments: the persistent barrier microbench shows a grid barrier is ~free but persistent loses or ties for large working sets, and whole-layer/FFN megakernel attempts lost to graphs of separate kernels (`MEGAKERNEL.md` §4/§10; `benchmarks/EXPERIMENTS.md` persistent rows). Source: `~/inference-optimization/techniques/launch-fusion/in-house-persistent-megakernel-attempts.md`.
- `mirage-mpk-persistent-runtime` (launch-fusion, confidence: high) — Compiled persistent task-graph runtime with event counters/data-as-flag handoff was rejected for the H200 decode layer (no Hopper top-k/NVFP4, no cross-task weight preload; kill line not met), matching hipEngine's persistent-megakernel no-go in `MEGAKERNEL.md` §10. Source: `~/inference-optimization/techniques/launch-fusion/mirage-mpk-persistent-runtime.md`.
- `whole-block-persistent-layer-kernels` (launch-fusion, confidence: high) — Whole-layer persistent launches (TileRT/sgl-muse-mega/FlyDSL) are Hopper/Blackwell/MI355X designs; hipEngine's own persistent/grid-barrier attempts at small T lost to graphs of separate kernels (`MEGAKERNEL.md` §10, `benchmarks/EXPERIMENTS.md` persistent rows) and the source itself says not to start it. Source: `~/inference-optimization/techniques/launch-fusion/whole-block-persistent-layer-kernels.md`.
- `gdn-chunked-wy-tensor-core-prefill` (linear-attention-ssm, confidence: high) — hipEngine built the FP32 chunked WY kernel `qwen4_exp_gdn_prefill_wy_f32_kernel` and closed GD-4 because it was 1.15-1.22x slower than tiled16/wave_norm at 512-2048 rows (2.26x slower than tiled16_multi); the earlier GPF-8 WY8 candidate failed the model quality gate at KL 0.056522 against 0.05. Loom's chunked prep+split BF16 path is the production alternative, so the WY tensor-core route is already tried and rejected. Source: `~/inference-optimization/techniques/linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md`.
- `l2-prefetch-from-preceding-kernel-or-comm-wait` (low-level-gpu, confidence: medium) — hipEngine’s primary targets are single-GPU and have no TP all-reduce/comm-wait path; local prefetch experiments are negative: benchmarks/EXPERIMENTS.md 2026-12-19 NemoChonk K-tile raw-weight prefetch was rejected, and RDNA3-TUNING-GUIDE.md §5.5 requires prefetch only at a measured overlap distance. No idle-DRAM/comm-wait bubble owner exists to host this. Source: `~/inference-optimization/techniques/low-level-gpu/l2-prefetch-from-preceding-kernel-or-comm-wait.md`.
- `l2-weight-prefetch-into-idle-bubbles` (low-level-gpu, confidence: high) — The technique was neutral or negative almost everywhere on H200; hipEngine’s single-GPU prefetch evidence is also negative (benchmarks/EXPERIMENTS.md 2026-12-19 NemoChonk K-tile raw-weight prefetch rejected) and RDNA3-TUNING-GUIDE.md §5.5 requires prefetch only at a measured overlap distance. Laguna’s prefetch4/8/16 variants are operand/register/LDS prefetch inside attention, not L2 weight prefetch into idle bubbles. Source: `~/inference-optimization/techniques/low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md`.
- `learned-prefill-context-compression` (model-specific, confidence: high) — The source reports mean KL 0.050-0.095 against BF16 for learned 8x prefill compression, far above hipEngine's production model-quality gate; hipEngine does not implement it and the quality cost makes it unacceptable for production. Source: `~/inference-optimization/techniques/model-specific/learned-prefill-context-compression.md`.
- `looped-recurrent-depth-inference` (model-specific, confidence: high) — The source rejected looped recurrent-depth inference: repeating a middle block T times cost ~25% decode on DeepSeek-V4.1/Qwen4-35B for no reliable quality gain (a single pass with the adapter's LoRA captured the NLL gain). hipEngine has no loop-adapter overlay and no supported model that requires it; Inkling2's architecture loops are model-defined, not this overlay. Source: `~/inference-optimization/techniques/model-specific/looped-recurrent-depth-inference.md`.
- `prefill-delayer-coalesce-later-turns` (prefill-batching, confidence: high) — The source's stock prefill delayer was killed or held in every arm: 1-user cycle +27.25%, walls mixed, and acceptance 1.4-1.7% lower at 16 users. hipEngine admits immediately (with an optional configurable batch window, not an admission hold), so adding a delayer would trade TTFT and acceptance for an unproven coalescing gain. Source: `~/inference-optimization/techniques/prefill-batching/prefill-delayer-coalesce-later-turns.md`.
- `two-stream-prefill-microbatch-overlap` (prefill-batching, confidence: high) — The source tried three two-stream prefill/micro-batch variants on H200 and killed all of them (SM/HBM interference, persistent-kernel deadlocks, memory caps; paired read lost ~90 ms per 16K chunk). hipEngine runs a single stream and has no multi-stream prefill micro-batch path; the evidence is negative. Source: `~/inference-optimization/techniques/prefill-batching/two-stream-prefill-microbatch-overlap.md`.
- `confidence-early-stop-drafting` (speculative, confidence: high) — The source itself killed confidence-based early stopping at 64 sessions and on the 4-user cycle, and hipEngine separately rejected cumulative-probability and top-2-margin early stops on Qwen4-35B-A3B (EXPERIMENTS rows 2026-12-17 MTP depth/early stopping) plus NemoChonk draft confidence gating (-0.6%). The retained mechanism is measured acceptance-triggered depth probing (AdaptiveDepthController/NemoChonk width-aware adaptive depth), not a probability threshold. Source: `~/inference-optimization/techniques/speculative/confidence-early-stop-drafting.md`.
- `drafter-choice-and-draft-depth` (speculative, confidence: high) — The source measured that a heavier 16-row block drafter gained +10.3 acceptance points but cost +49.8% time per token, per-type draft caps were neutral/negative, and a forced 16-row window lost 18.1%. hipEngine's adaptive depth already probes adjacent depths from measured tokens/ms, and its streak/reserve-4 adaptive policies were rejected on Qwen4-35B-A3B (EXPERIMENTS rows 2026-12-17 Adaptive MTP); drafter choice is fixed by the checkpoint/artifact rather than tuned per text type. Source: `~/inference-optimization/techniques/speculative/drafter-choice-and-draft-depth.md`.
- `mtp-head-finetuning-and-adapter-alignment` (speculative, confidence: high) — The source measured own-output distillation into the MTP head as no acceptance gain (KL halved but response-token top-1 stayed 0.685 and vLLM acceptance moved within noise); adapter alignment is unmeasured and requires a training stack. hipEngine is a torch-free inference runtime that loads checkpoint MTP heads as-is and has no fine-tuning/LoRA-alignment pipeline, so this is outside runtime scope unless external training evidence appears. Source: `~/inference-optimization/techniques/speculative/mtp-head-finetuning-and-adapter-alignment.md`.
- `rejected-drafter-alternatives-survey` (speculative, confidence: medium) — The source survey rejects layer-skip self-speculation, Medusa/Hydra heads, lookahead decoding, REST and target draft adapters against MTP/lookup chain verification, with literature evidence (layer-skip acceptance 0.038 vs MTP 0.8-0.9). hipEngine has no Medusa/Hydra/lookahead/REST providers and already uses checkpoint MTP, DFlash and request-local lookup; the source's GDN tree caveat is consistent with hipEngine's tree verification being limited to an explicit one-request PARO route. Source: `~/inference-optimization/techniques/speculative/rejected-drafter-alternatives-survey.md`.
- `speculative-riders-cold-chunk-lru-eviction-trap` (speculative, confidence: high) — The source paired A/B showed 8-token DFlash verify riders in mixed cold prefill chunks regressed -1.95% overall (-4.5% at 32 users) through an LRU prefix-eviction cascade of 452k re-prefilled tokens, and gating riders to warm unchunked prefills still lost -0.30%. hipEngine has a radix/prefix cache and Qwen4Exp mixed serving, so the same failure mode argues against mixing speculative verify riders into cold prefill chunks; keep mixed passes scoped as implemented. Source: `~/inference-optimization/techniques/speculative/speculative-riders-cold-chunk-lru-eviction-trap.md`.

## Appendix A. All reviewed techniques

Complete index of all 894 techniques. Full descriptions, pointers, and revisit plans are in `INFERENCE-OPTIMIZATION-TRIAGE.json`; candidate details are in Section 4 above.

| ID | Category | Disposition | Priority | Confidence | Corpus source |
| --- | --- | --- | --- | --- | --- |
| `amd-mfma-attention-transposed-scores` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/amd-mfma-attention-transposed-scores.md` |
| `attention-cta-decomposition-variants` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/attention-cta-decomposition-variants.md` |
| `attention-kv-pipeline-stage-tuning` | `attention-kernels` | reference | none | high | `techniques/attention-kernels/attention-kv-pipeline-stage-tuning.md` |
| `attention-output-gate-fused-epilogue` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/attention-output-gate-fused-epilogue.md` |
| `attention-prologue-load-hoisting` | `attention-kernels` | candidate | P3 | medium | `techniques/attention-kernels/attention-prologue-load-hoisting.md` |
| `batch1-sliding-verify-one-tile-per-cta` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/batch1-sliding-verify-one-tile-per-cta.md` |
| `bf16-q-with-fp8-kv` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/bf16-q-with-fp8-kv.md` |
| `cluster-dsmem-split-merge` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/cluster-dsmem-split-merge.md` |
| `conditional-o-rescale-skip` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/conditional-o-rescale-skip.md` |
| `contiguous-kv-gather-before-fa3` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/contiguous-kv-gather-before-fa3.md` |
| `cooperative-finalize-grid-barrier` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/cooperative-finalize-grid-barrier.md` |
| `custom-paged-verify-attention-dflash` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/custom-paged-verify-attention-dflash.md` |
| `decode-attention-instruction-diet` | `attention-kernels` | reference | none | high | `techniques/attention-kernels/decode-attention-instruction-diet.md` |
| `device-dependent-attention-tile-shapes` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/device-dependent-attention-tile-shapes.md` |
| `dynamic-chunk-claiming-attention` | `attention-kernels` | reference | none | high | `techniques/attention-kernels/dynamic-chunk-claiming-attention.md` |
| `fa3-intra-warpgroup-pipelining-pingpong` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fa3-intra-warpgroup-pipelining-pingpong.md` |
| `fa3-split-count-override` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fa3-split-count-override.md` |
| `fa4-tcgen05-attention-tmem` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fa4-tcgen05-attention-tmem.md` |
| `fixed-reference-max-atomic-split-merge` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fixed-reference-max-atomic-split-merge.md` |
| `flashmla-seesaw-schedule` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/flashmla-seesaw-schedule.md` |
| `fp8-k-direct-to-mma-fragments` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fp8-k-direct-to-mma-fragments.md` |
| `fp8-prefill-reverse-key-order-subnormal-fix` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fp8-prefill-reverse-key-order-subnormal-fix.md` |
| `fp8-v-transpose-for-pv-wgmma` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fp8-v-transpose-for-pv-wgmma.md` |
| `fp8-wgmma-attention-sm90` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/fp8-wgmma-attention-sm90.md` |
| `fused-split-merge-epilogue` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/fused-split-merge-epilogue.md` |
| `gqa-cluster-tma-multicast` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/gqa-cluster-tma-multicast.md` |
| `gqa-packed-decode-attention` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/gqa-packed-decode-attention.md` |
| `gqa-shared-flash-prefill-mma-sync` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/gqa-shared-flash-prefill-mma-sync.md` |
| `hybrid-custom-attention-dispatch` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/hybrid-custom-attention-dispatch.md` |
| `indexer-block-scorer-queries-in-registers` | `attention-kernels` | candidate | P3 | medium | `techniques/attention-kernels/indexer-block-scorer-queries-in-registers.md` |
| `int8-gqa-decode-attention` | `attention-kernels` | candidate | P2 | medium | `techniques/attention-kernels/int8-gqa-decode-attention.md` |
| `int8-qk-sageattention-prefill` | `attention-kernels` | candidate | P3 | medium | `techniques/attention-kernels/int8-qk-sageattention-prefill.md` |
| `interior-tile-mask-elision` | `attention-kernels` | candidate | P3 | medium | `techniques/attention-kernels/interior-tile-mask-elision.md` |
| `kv-head-pair-full-cache-line` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/kv-head-pair-full-cache-line.md` |
| `last-arriver-split-merge-ticket` | `attention-kernels` | reference | none | high | `techniques/attention-kernels/last-arriver-split-merge-ticket.md` |
| `latent-sparse-attention-clustered-buckets` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/latent-sparse-attention-clustered-buckets.md` |
| `mla-selected-latent-split-vectorized-staging` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/mla-selected-latent-split-vectorized-staging.md` |
| `mufu-ex2-bound-hd64-attention` | `attention-kernels` | reference | none | high | `techniques/attention-kernels/mufu-ex2-bound-hd64-attention.md` |
| `narrow-query-cluster-verify-attention` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/narrow-query-cluster-verify-attention.md` |
| `one-round-parallel-split-merge` | `attention-kernels` | candidate | P3 | medium | `techniques/attention-kernels/one-round-parallel-split-merge.md` |
| `paged-int8-kv-attention-vllm-plugin` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/paged-int8-kv-attention-vllm-plugin.md` |
| `paged-kv-page-table-ring-lookahead` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/paged-kv-page-table-ring-lookahead.md` |
| `pdl-in-decode-attention` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/pdl-in-decode-attention.md` |
| `pre-turing-sparse-flash-attention-tile` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/pre-turing-sparse-flash-attention-tile.md` |
| `producer-side-fp8-k-expansion-attention` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/producer-side-fp8-k-expansion-attention.md` |
| `qsa-block-topk-register-width-dispatch` | `attention-kernels` | reference | none | high | `techniques/attention-kernels/qsa-block-topk-register-width-dispatch.md` |
| `query-in-registers-mma-fragments` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/query-in-registers-mma-fragments.md` |
| `query-in-tmem-ts-mma` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/query-in-tmem-ts-mma.md` |
| `separate-k-v-stage-barriers` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/separate-k-v-stage-barriers.md` |
| `shape-based-attention-launch-planner` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/shape-based-attention-launch-planner.md` |
| `sparse-attention-tensor-core-prefill` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/sparse-attention-tensor-core-prefill.md` |
| `sparse-indexer-reuse-across-draft-steps` | `attention-kernels` | candidate | P3 | medium | `techniques/attention-kernels/sparse-indexer-reuse-across-draft-steps.md` |
| `sparse-indexer-tensor-core-scoring` | `attention-kernels` | candidate | P1 | medium | `techniques/attention-kernels/sparse-indexer-tensor-core-scoring.md` |
| `sparse-indexer-topk-selection` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/sparse-indexer-topk-selection.md` |
| `split-kv-flash-decoding` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/split-kv-flash-decoding.md` |
| `split-kv-multi-query-verify-attention` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/split-kv-multi-query-verify-attention.md` |
| `split-kv-split-count-policy` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/split-kv-split-count-policy.md` |
| `split-partial-layout` | `attention-kernels` | implemented | none | high | `techniques/attention-kernels/split-partial-layout.md` |
| `stream-k-flat-key-partition` | `attention-kernels` | candidate | P3 | low | `techniques/attention-kernels/stream-k-flat-key-partition.md` |
| `two-cta-attention-pairs` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/two-cta-attention-pairs.md` |
| `two-token-per-cta-longest-tiles-first-prefill-gqa` | `attention-kernels` | candidate | P2 | high | `techniques/attention-kernels/two-token-per-cta-longest-tiles-first-prefill-gqa.md` |
| `two-warpgroups-per-kv-head-alternate-stages` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/two-warpgroups-per-kv-head-alternate-stages.md` |
| `verify-attention-negative-results` | `attention-kernels` | reference | none | high | `techniques/attention-kernels/verify-attention-negative-results.md` |
| `volta-mqa-sparse-attention-hmma` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/volta-mqa-sparse-attention-hmma.md` |
| `xqa-stage-split-attention` | `attention-kernels` | not-applicable | none | high | `techniques/attention-kernels/xqa-stage-split-attention.md` |
| `avx2-exact-vpdpbusd-emulation-t16` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/avx2-exact-vpdpbusd-emulation-t16.md` |
| `barrier-free-small-cpu-expert-schedule` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/barrier-free-small-cpu-expert-schedule.md` |
| `cpu-expert-layout-word-transposes` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/cpu-expert-layout-word-transposes.md` |
| `cpu-trellis-decode-port-limit-analysis` | `cpu-kernels` | reference | none | high | `techniques/cpu-kernels/cpu-trellis-decode-port-limit-analysis.md` |
| `ggml-kquant-iquant-cpu-expert-kernels` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md` |
| `hardware-tuned-cpu-expert-host-avx512-ddr5` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/hardware-tuned-cpu-expert-host-avx512-ddr5.md` |
| `iq1s-delta-shift-fold-activation-sums` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/iq1s-delta-shift-fold-activation-sums.md` |
| `multi-token-cpu-gemv-weight-decode-reuse` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/multi-token-cpu-gemv-weight-decode-reuse.md` |
| `phased-fork-join-cpu-moe-atomics-free-merge` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/phased-fork-join-cpu-moe-atomics-free-merge.md` |
| `pinned-spin-then-park-cpu-expert-pool` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/pinned-spin-then-park-cpu-expert-pool.md` |
| `shared-cpu-lane-layer-split` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/shared-cpu-lane-layer-split.md` |
| `spinning-threads-own-physical-core` | `cpu-kernels` | reference | none | medium | `techniques/cpu-kernels/spinning-threads-own-physical-core.md` |
| `t16-trellis-avx-vnni-fused-decode-gemv` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/t16-trellis-avx-vnni-fused-decode-gemv.md` |
| `thread-layout-from-affinity-mask` | `cpu-kernels` | reference | none | high | `techniques/cpu-kernels/thread-layout-from-affinity-mask.md` |
| `unsigned-offset-vnni-signed-codebook` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/unsigned-offset-vnni-signed-codebook.md` |
| `vnni-int8-dot-runtime-isa-dispatch` | `cpu-kernels` | not-applicable | none | high | `techniques/cpu-kernels/vnni-int8-dot-runtime-isa-dispatch.md` |
| `activation-tma-multicast-cluster` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/activation-tma-multicast-cluster.md` |
| `amd-native-lora-decode-kernels` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/amd-native-lora-decode-kernels.md` |
| `amd-wvsplitk-gemv-decode-lessons` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/amd-wvsplitk-gemv-decode-lessons.md` |
| `ampere-uint4-bf16-mmvf` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/ampere-uint4-bf16-mmvf.md` |
| `bf16-11bit-lossless-codec-escape-cliff` | `gemm-gemv` | rejected | none | high | `techniques/gemm-gemv/bf16-11bit-lossless-codec-escape-cliff.md` |
| `bm64-bn64-cp-async-int8-prefill-vs-ksplit8-verify` | `gemm-gemv` | reference | none | medium | `techniques/gemm-gemv/bm64-bn64-cp-async-int8-prefill-vs-ksplit8-verify.md` |
| `bulk-async-reduce-split-k` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/bulk-async-reduce-split-k.md` |
| `cluster-dsmem-split-k-combine` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/cluster-dsmem-split-k-combine.md` |
| `cluster-split-k-skinny-bf16-gemm` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/cluster-split-k-skinny-bf16-gemm.md` |
| `coded-weight-exception-correction` | `gemm-gemv` | candidate | P3 | low | `techniques/gemm-gemv/coded-weight-exception-correction.md` |
| `cp-async-cg-ldmatrix-small-m-gemv` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/cp-async-cg-ldmatrix-small-m-gemv.md` |
| `cp-async-weight-staging-bytes-in-flight` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/cp-async-weight-staging-bytes-in-flight.md` |
| `cublaslt-hard-to-beat-dense-bf16-m128` | `gemm-gemv` | reference | none | high | `techniques/gemm-gemv/cublaslt-hard-to-beat-dense-bf16-m128.md` |
| `cublaslt-offline-algorithm-search` | `gemm-gemv` | candidate | P2 | high | `techniques/gemm-gemv/cublaslt-offline-algorithm-search.md` |
| `decode-gemv-split-k-sizing` | `gemm-gemv` | candidate | P2 | high | `techniques/gemm-gemv/decode-gemv-split-k-sizing.md` |
| `dequant-then-cublas-prefill` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/dequant-then-cublas-prefill.md` |
| `dequant-to-smem-ss-wgmma` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/dequant-to-smem-ss-wgmma.md` |
| `early-smem-stage-release` | `gemm-gemv` | not-applicable | none | medium | `techniques/gemm-gemv/early-smem-stage-release.md` |
| `exact-fp32-router-bf16-hi-lo-split` | `gemm-gemv` | candidate | P2 | high | `techniques/gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md` |
| `exact-fp32-router-ffma-tiny-m` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/exact-fp32-router-ffma-tiny-m.md` |
| `exl3-int8-gemv-pf4-prefetch` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/exl3-int8-gemv-pf4-prefetch.md` |
| `exl3-trellis-mma-decode-gemv` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/exl3-trellis-mma-decode-gemv.md` |
| `full-k-per-cta-small-m-gemv` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/full-k-per-cta-small-m-gemv.md` |
| `fused-dequant-tiled-prefill-gemm` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/fused-dequant-tiled-prefill-gemm.md` |
| `fused-router-latent-projection-gemm` | `gemm-gemv` | not-applicable | none | medium | `techniques/gemm-gemv/fused-router-latent-projection-gemm.md` |
| `gemm-library-silent-algorithm-traps` | `gemm-gemv` | reference | none | high | `techniques/gemm-gemv/gemm-library-silent-algorithm-traps.md` |
| `gemv-activation-smem-staging` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/gemv-activation-smem-staging.md` |
| `group-major-scale-cp-async-3stage-verify-gemm` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/group-major-scale-cp-async-3stage-verify-gemm.md` |
| `hadamard-in-register-gemv-input` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/hadamard-in-register-gemv-input.md` |
| `hipblaslt-tuning-override-table` | `gemm-gemv` | candidate | P1 | high | `techniques/gemm-gemv/hipblaslt-tuning-override-table.md` |
| `in-gemm-last-cta-split-k-reduce` | `gemm-gemv` | candidate | P3 | medium | `techniques/gemm-gemv/in-gemm-last-cta-split-k-reduce.md` |
| `int8-imma-q8-0-prefill-gemm` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/int8-imma-q8-0-prefill-gemm.md` |
| `int8-mma-small-batch-verify-gemm` | `gemm-gemv` | candidate | P2 | high | `techniques/gemm-gemv/int8-mma-small-batch-verify-gemm.md` |
| `interleaved-small-batch-mmvq-per-arch-tables` | `gemm-gemv` | candidate | P3 | medium | `techniques/gemm-gemv/interleaved-small-batch-mmvq-per-arch-tables.md` |
| `l2-x-reread-model-skinny-gemm` | `gemm-gemv` | reference | none | medium | `techniques/gemm-gemv/l2-x-reread-model-skinny-gemm.md` |
| `lossless-12bit-coded-bf16-gemv` | `gemm-gemv` | candidate | P3 | low | `techniques/gemm-gemv/lossless-12bit-coded-bf16-gemv.md` |
| `lossless-bf16-in-gemm-large-m` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/lossless-bf16-in-gemm-large-m.md` |
| `marlin-w4a8-int8-activation` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/marlin-w4a8-int8-activation.md` |
| `metal4-nax-cooperative-matmul2d-prefill` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/metal4-nax-cooperative-matmul2d-prefill.md` |
| `mixed-input-rs-wgmma-mainloop` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/mixed-input-rs-wgmma-mainloop.md` |
| `mmq-int8-tensor-core-gguf-gemm` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/mmq-int8-tensor-core-gguf-gemm.md` |
| `multi-token-gemv-weight-reuse` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/multi-token-gemv-weight-reuse.md` |
| `nvfp4-dp4a-integer-gemv` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/nvfp4-dp4a-integer-gemv.md` |
| `pad-m-to-dodge-cublas-cliff` | `gemm-gemv` | candidate | P3 | medium | `techniques/gemm-gemv/pad-m-to-dodge-cublas-cliff.md` |
| `per-format-kernel-specialization` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/per-format-kernel-specialization.md` |
| `per-shape-dense-projection-partitioning` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/per-shape-dense-projection-partitioning.md` |
| `per-tensor-fp8-via-block-scaled-mma` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/per-tensor-fp8-via-block-scaled-mma.md` |
| `persistent-tma-mbarrier-ring-gemm-sm120` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/persistent-tma-mbarrier-ring-gemm-sm120.md` |
| `pretransposed-nn-weight-layout-cublas` | `gemm-gemv` | candidate | P3 | medium | `techniques/gemm-gemv/pretransposed-nn-weight-layout-cublas.md` |
| `q6k-q5k-plane-reorder-gemv` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/q6k-q5k-plane-reorder-gemv.md` |
| `q6k-single-dp4a-offset-fold` | `gemm-gemv` | rejected | none | high | `techniques/gemm-gemv/q6k-single-dp4a-offset-fold.md` |
| `q6k-wave4-gate-by-n-out` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/q6k-wave4-gate-by-n-out.md` |
| `q8-0-planar-dp4a-gemv` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/q8-0-planar-dp4a-gemv.md` |
| `sm52-warps-per-row-hoisted-q8-0-mmvq` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/sm52-warps-per-row-hoisted-q8-0-mmvq.md` |
| `small-m-w4a16-cta-stage-schedules` | `gemm-gemv` | reference | none | medium | `techniques/gemm-gemv/small-m-w4a16-cta-stage-schedules.md` |
| `small-n-bf16-mma-gemv` | `gemm-gemv` | candidate | P2 | medium | `techniques/gemm-gemv/small-n-bf16-mma-gemv.md` |
| `software-prefetch-next-k-step` | `gemm-gemv` | candidate | P2 | high | `techniques/gemm-gemv/software-prefetch-next-k-step.md` |
| `split-k-cost-model-large-m` | `gemm-gemv` | reference | none | high | `techniques/gemm-gemv/split-k-cost-model-large-m.md` |
| `stream-k-and-tile-stealing` | `gemm-gemv` | candidate | P3 | low | `techniques/gemm-gemv/stream-k-and-tile-stealing.md` |
| `swap-ab-mma-sync-tiny-token-tiles` | `gemm-gemv` | not-applicable | none | high | `techniques/gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md` |
| `taller-tiles-amortize-activation-reads` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/taller-tiles-amortize-activation-reads.md` |
| `tensor-core-prefill-dense-projections` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/tensor-core-prefill-dense-projections.md` |
| `tensor-cores-win-exact-gemv` | `gemm-gemv` | rejected | none | medium | `techniques/gemm-gemv/tensor-cores-win-exact-gemv.md` |
| `token-count-kernel-dispatch` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/token-count-kernel-dispatch.md` |
| `trellis-int8-dot-product-gemv` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/trellis-int8-dot-product-gemv.md` |
| `two-rows-per-wave-drafter-body-gemv` | `gemm-gemv` | candidate | P3 | medium | `techniques/gemm-gemv/two-rows-per-wave-drafter-body-gemv.md` |
| `volta-m8n8k4-register-dequant-gemm` | `gemm-gemv` | implemented | none | medium | `techniques/gemm-gemv/volta-m8n8k4-register-dequant-gemm.md` |
| `warp-interleaved-weight-layout` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/warp-interleaved-weight-layout.md` |
| `warp-per-row-full-k-skinny-gemv` | `gemm-gemv` | implemented | none | high | `techniques/gemm-gemv/warp-per-row-full-k-skinny-gemv.md` |
| `apple-gpu-dvfs-bf16-streaming-clock-drop` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/apple-gpu-dvfs-bf16-streaming-clock-drop.md` |
| `cpu-rapl-cap-and-cpu-temp-pump-curve` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/cpu-rapl-cap-and-cpu-temp-pump-curve.md` |
| `cuda-toolkit-pin-and-arch-fallbacks-volta` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/cuda-toolkit-pin-and-arch-fallbacks-volta.md` |
| `dram-refresh-frequency-tuning-cpu-experts` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/dram-refresh-frequency-tuning-cpu-experts.md` |
| `filesystem-choice-for-random-preads` | `hardware-os` | reference | none | medium | `techniques/hardware-os/filesystem-choice-for-random-preads.md` |
| `geforce-fp32-accumulate-tensor-unlock` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/geforce-fp32-accumulate-tensor-unlock.md` |
| `gpu-clock-locking-during-decode` | `hardware-os` | rejected | none | high | `techniques/hardware-os/gpu-clock-locking-during-decode.md` |
| `gpu-power-cap-software-fan-curve` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/gpu-power-cap-software-fan-curve.md` |
| `hardware-generic-memory-compression` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/hardware-generic-memory-compression.md` |
| `macos-eviction-probing-memory-governor` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/macos-eviction-probing-memory-governor.md` |
| `macos-pread-2gib-einval-and-metal-untracked-rw-hazard` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/macos-pread-2gib-einval-and-metal-untracked-rw-hazard.md` |
| `maxwell-p2-state-clock-strap-and-non-ecc-gddr5` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/maxwell-p2-state-clock-strap-and-non-ecc-gddr5.md` |
| `mi50-platform-state-dpm-cap-rocm` | `hardware-os` | reference | none | high | `techniques/hardware-os/mi50-platform-state-dpm-cap-rocm.md` |
| `never-wedge-host-resource-caps` | `hardware-os` | reference | none | medium | `techniques/hardware-os/never-wedge-host-resource-caps.md` |
| `per-arch-native-build-targets` | `hardware-os` | implemented | none | high | `techniques/hardware-os/per-arch-native-build-targets.md` |
| `prefill-gemm-power-throttling` | `hardware-os` | reference | none | high | `techniques/hardware-os/prefill-gemm-power-throttling.md` |
| `readahead-tuning-for-mapped-weights` | `hardware-os` | implemented | none | high | `techniques/hardware-os/readahead-tuning-for-mapped-weights.md` |
| `rocm-host-memory-reclaim-and-queue-pitfalls` | `hardware-os` | candidate | P2 | medium | `techniques/hardware-os/rocm-host-memory-reclaim-and-queue-pitfalls.md` |
| `rocm-side-stream-overlap-correctness` | `hardware-os` | reference | none | high | `techniques/hardware-os/rocm-side-stream-overlap-correctness.md` |
| `single-source-cuda-on-hip` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/single-source-cuda-on-hip.md` |
| `uclamp-min-rank-thread-frequency` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/uclamp-min-rank-thread-frequency.md` |
| `wddm-sysmem-fallback-vram-budget` | `hardware-os` | not-applicable | none | high | `techniques/hardware-os/wddm-sysmem-fallback-vram-budget.md` |
| `compressed-window-kv-speculative-rewind` | `kv-cache` | implemented | none | high | `techniques/kv-cache/compressed-window-kv-speculative-rewind.md` |
| `cpu-kv-offload-tier-geometry-and-token-sizing` | `kv-cache` | reference | none | high | `techniques/kv-cache/cpu-kv-offload-tier-geometry-and-token-sizing.md` |
| `cross-layer-kv-source-layers` | `kv-cache` | not-applicable | none | high | `techniques/kv-cache/cross-layer-kv-source-layers.md` |
| `expanded-image-prefix-cache-keys` | `kv-cache` | candidate | P2 | high | `techniques/kv-cache/expanded-image-prefix-cache-keys.md` |
| `fp8-e4m3-kv-cache` | `kv-cache` | not-applicable | none | high | `techniques/kv-cache/fp8-e4m3-kv-cache.md` |
| `free-out-of-window-swa-slots` | `kv-cache` | not-applicable | none | medium | `techniques/kv-cache/free-out-of-window-swa-slots.md` |
| `hadamard-lloyd-max-3bit-kv-codec` | `kv-cache` | rejected | none | high | `techniques/kv-cache/hadamard-lloyd-max-3bit-kv-codec.md` |
| `hadamard-q4-and-k8v4-kv-formats` | `kv-cache` | rejected | none | high | `techniques/kv-cache/hadamard-q4-and-k8v4-kv-formats.md` |
| `hicache-host-kv-pool-sizing` | `kv-cache` | reference | none | high | `techniques/kv-cache/hicache-host-kv-pool-sizing.md` |
| `hicache-writeback-copy-batching` | `kv-cache` | reference | none | high | `techniques/kv-cache/hicache-writeback-copy-batching.md` |
| `hybrid-kv-group-sizing-vllm` | `kv-cache` | not-applicable | none | high | `techniques/kv-cache/hybrid-kv-group-sizing-vllm.md` |
| `hybrid-prefix-cache-periodic-state-anchors` | `kv-cache` | implemented | none | high | `techniques/kv-cache/hybrid-prefix-cache-periodic-state-anchors.md` |
| `int8-per-token-head-kv-cache` | `kv-cache` | implemented | none | high | `techniques/kv-cache/int8-per-token-head-kv-cache.md` |
| `kivi-asymmetric-2bit-kv-cache` | `kv-cache` | rejected | none | high | `techniques/kv-cache/kivi-asymmetric-2bit-kv-cache.md` |
| `kv-quantization-capacity-not-decode-speed` | `kv-cache` | reference | none | high | `techniques/kv-cache/kv-quantization-capacity-not-decode-speed.md` |
| `kvarn-variance-normalized-kv` | `kv-cache` | rejected | none | high | `techniques/kv-cache/kvarn-variance-normalized-kv.md` |
| `llamacpp-mixed-kv-types-cpu-fallback` | `kv-cache` | reference | none | high | `techniques/kv-cache/llamacpp-mixed-kv-types-cpu-fallback.md` |
| `longest-common-token-prefix-reuse` | `kv-cache` | implemented | none | high | `techniques/kv-cache/longest-common-token-prefix-reuse.md` |
| `model-native-fp4-compressed-kv-storage` | `kv-cache` | not-applicable | none | high | `techniques/kv-cache/model-native-fp4-compressed-kv-storage.md` |
| `multi-session-prefix-cache-host-parking` | `kv-cache` | candidate | P2 | medium | `techniques/kv-cache/multi-session-prefix-cache-host-parking.md` |
| `multi-token-step-kv-window-ring-sizing` | `kv-cache` | implemented | none | high | `techniques/kv-cache/multi-token-step-kv-window-ring-sizing.md` |
| `nvfp4-qat-matched-kv-cache` | `kv-cache` | candidate | P3 | medium | `techniques/kv-cache/nvfp4-qat-matched-kv-cache.md` |
| `paged-kv-16-token-blocks-refcounted` | `kv-cache` | implemented | none | high | `techniques/kv-cache/paged-kv-16-token-blocks-refcounted.md` |
| `physical-address-sorted-kv-reads` | `kv-cache` | reference | none | high | `techniques/kv-cache/physical-address-sorted-kv-reads.md` |
| `prompt-boundary-checkpoints-exact-retry` | `kv-cache` | candidate | P3 | high | `techniques/kv-cache/prompt-boundary-checkpoints-exact-retry.md` |
| `protected-lru-prefix-cache-segment` | `kv-cache` | candidate | P3 | medium | `techniques/kv-cache/protected-lru-prefix-cache-segment.md` |
| `radix-tree-partial-prefix-eviction` | `kv-cache` | candidate | P3 | medium | `techniques/kv-cache/radix-tree-partial-prefix-eviction.md` |
| `slots-vs-context-capacity-trade` | `kv-cache` | reference | none | high | `techniques/kv-cache/slots-vs-context-capacity-trade.md` |
| `speculative-state-in-prefix-cache` | `kv-cache` | implemented | none | high | `techniques/kv-cache/speculative-state-in-prefix-cache.md` |
| `swa-kv-pool-ratio-sizing` | `kv-cache` | implemented | none | high | `techniques/kv-cache/swa-kv-pool-ratio-sizing.md` |
| `weight-repack-allocator-fragmentation-fix` | `kv-cache` | not-applicable | none | high | `techniques/kv-cache/weight-repack-allocator-fragmentation-fix.md` |
| `cluster-dsmem-boundary-norm` | `launch-fusion` | implemented | none | medium | `techniques/launch-fusion/cluster-dsmem-boundary-norm.md` |
| `cohere-moe-megakernel` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/cohere-moe-megakernel.md` |
| `cooperative-single-launch-draft-steps` | `launch-fusion` | candidate | P3 | low | `techniques/launch-fusion/cooperative-single-launch-draft-steps.md` |
| `cuda-graph-executable-ring` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/cuda-graph-executable-ring.md` |
| `cuda-graph-lifetime-safety-rules` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/cuda-graph-lifetime-safety-rules.md` |
| `cuda-graph-per-decode-step-shape` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/cuda-graph-per-decode-step-shape.md` |
| `cuda-graphs-per-verify-width` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/cuda-graphs-per-verify-width.md` |
| `decode-small-kernel-fusion-sweep` | `launch-fusion` | reference | none | high | `techniques/launch-fusion/decode-small-kernel-fusion-sweep.md` |
| `deepinfer-layer-fusion` | `launch-fusion` | implemented | none | medium | `techniques/launch-fusion/deepinfer-layer-fusion.md` |
| `deferred-rmsnorm-into-consumer-gemm` | `launch-fusion` | candidate | P3 | low | `techniques/launch-fusion/deferred-rmsnorm-into-consumer-gemm.md` |
| `early-pre-expert-norm` | `launch-fusion` | not-applicable | none | medium | `techniques/launch-fusion/early-pre-expert-norm.md` |
| `fused-allreduce-residual-rmsnorm` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/fused-allreduce-residual-rmsnorm.md` |
| `fused-fwht32-in-norm-and-attention-epilogues` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/fused-fwht32-in-norm-and-attention-epilogues.md` |
| `fused-gate-up-swiglu` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/fused-gate-up-swiglu.md` |
| `fused-gated-attention-call` | `launch-fusion` | candidate | P2 | medium | `techniques/launch-fusion/fused-gated-attention-call.md` |
| `fused-projections-shared-input` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/fused-projections-shared-input.md` |
| `fused-qk-norm-rope-kv-store` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/fused-qk-norm-rope-kv-store.md` |
| `fused-residual-add-rmsnorm` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/fused-residual-add-rmsnorm.md` |
| `graph-capturable-device-side-params` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/graph-capturable-device-side-params.md` |
| `graph-replay-safe-flags-and-dependency-counters` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/graph-replay-safe-flags-and-dependency-counters.md` |
| `graph-stream-priority-launch-order` | `launch-fusion` | rejected | none | medium | `techniques/launch-fusion/graph-stream-priority-launch-order.md` |
| `hazy-paged-smem-megakernel` | `launch-fusion` | rejected | none | high | `techniques/launch-fusion/hazy-paged-smem-megakernel.md` |
| `in-house-persistent-megakernel-attempts` | `launch-fusion` | rejected | none | high | `techniques/launch-fusion/in-house-persistent-megakernel-attempts.md` |
| `kimi-k3-gb300-specialized-decode` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/kimi-k3-gb300-specialized-decode.md` |
| `mirage-mpk-persistent-runtime` | `launch-fusion` | rejected | none | high | `techniques/launch-fusion/mirage-mpk-persistent-runtime.md` |
| `one-warp-routing-prep-overlapped-with-pdl` | `launch-fusion` | implemented | none | medium | `techniques/launch-fusion/one-warp-routing-prep-overlapped-with-pdl.md` |
| `pdl-chain-vs-megakernel` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/pdl-chain-vs-megakernel.md` |
| `pdl-edge-selection-co-residency` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/pdl-edge-selection-co-residency.md` |
| `pdl-library-kernel-coverage` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/pdl-library-kernel-coverage.md` |
| `pdl-trigger-wait-placement` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/pdl-trigger-wait-placement.md` |
| `pdl-weight-preload-before-wait` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/pdl-weight-preload-before-wait.md` |
| `producer-epilogue-activation-quant` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/producer-epilogue-activation-quant.md` |
| `q8-1-activation-cache-precise-invalidation` | `launch-fusion` | implemented | none | medium | `techniques/launch-fusion/q8-1-activation-cache-precise-invalidation.md` |
| `side-stream-graph-branches` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/side-stream-graph-branches.md` |
| `trtllm-decode-schedule` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/trtllm-decode-schedule.md` |
| `trtllm-fused-routing-glue-kernels` | `launch-fusion` | implemented | none | high | `techniques/launch-fusion/trtllm-fused-routing-glue-kernels.md` |
| `vllm-dsv4-hopper-specialized-decode` | `launch-fusion` | not-applicable | none | high | `techniques/launch-fusion/vllm-dsv4-hopper-specialized-decode.md` |
| `whole-block-persistent-layer-kernels` | `launch-fusion` | rejected | none | high | `techniques/launch-fusion/whole-block-persistent-layer-kernels.md` |
| `deltanet-spec-kernel-bounds-fix` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/deltanet-spec-kernel-bounds-fix.md` |
| `fused-deltanet-gdp-conv-recurrence-norm-megakernel` | `linear-attention-ssm` | candidate | P3 | low | `techniques/linear-attention-ssm/fused-deltanet-gdp-conv-recurrence-norm-megakernel.md` |
| `gdn-causal-conv1d-silu-fused` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-causal-conv1d-silu-fused.md` |
| `gdn-chunked-wy-tensor-core-prefill` | `linear-attention-ssm` | rejected | none | high | `techniques/linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md` |
| `gdn-decode-amd-gfx942-layouts` | `linear-attention-ssm` | implemented | none | medium | `techniques/linear-attention-ssm/gdn-decode-amd-gfx942-layouts.md` |
| `gdn-decode-decay-hoist-barrier-cut` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-decode-decay-hoist-barrier-cut.md` |
| `gdn-decode-one-token-nontemporal-state` | `linear-attention-ssm` | candidate | P3 | medium | `techniques/linear-attention-ssm/gdn-decode-one-token-nontemporal-state.md` |
| `gdn-decode-persistent-prefetch` | `linear-attention-ssm` | not-applicable | none | medium | `techniques/linear-attention-ssm/gdn-decode-persistent-prefetch.md` |
| `gdn-decode-register-resident-state` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-decode-register-resident-state.md` |
| `gdn-decode-transposed-zero-barrier` | `linear-attention-ssm` | candidate | P3 | medium | `techniques/linear-attention-ssm/gdn-decode-transposed-zero-barrier.md` |
| `gdn-decode-value-column-split` | `linear-attention-ssm` | candidate | P3 | medium | `techniques/linear-attention-ssm/gdn-decode-value-column-split.md` |
| `gdn-gated-rmsnorm-half-warp` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-gated-rmsnorm-half-warp.md` |
| `gdn-in-kernel-prefix-snapshot` | `linear-attention-ssm` | candidate | P2 | medium | `techniques/linear-attention-ssm/gdn-in-kernel-prefix-snapshot.md` |
| `gdn-keyhead-grouped-recurrent-prefill` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-keyhead-grouped-recurrent-prefill.md` |
| `gdn-mixed-step-row-split` | `linear-attention-ssm` | not-applicable | none | high | `techniques/linear-attention-ssm/gdn-mixed-step-row-split.md` |
| `gdn-scan-input-prefetch-smem-cut` | `linear-attention-ssm` | not-applicable | none | medium | `techniques/linear-attention-ssm/gdn-scan-input-prefetch-smem-cut.md` |
| `gdn-state-half-precision-storage-fp32-math` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md` |
| `gdn-tcgen05-tmem-scan-roadmap` | `linear-attention-ssm` | not-applicable | none | high | `techniques/linear-attention-ssm/gdn-tcgen05-tmem-scan-roadmap.md` |
| `gdn-token-walk-recurrent-prefill` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-token-walk-recurrent-prefill.md` |
| `gdn-two-pass-prep-scan-prefill` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/gdn-two-pass-prep-scan-prefill.md` |
| `replay-ssm-verify-rollback` | `linear-attention-ssm` | candidate | P2 | medium | `techniques/linear-attention-ssm/replay-ssm-verify-rollback.md` |
| `snapshot-recurrent-state-rollback` | `linear-attention-ssm` | implemented | none | high | `techniques/linear-attention-ssm/snapshot-recurrent-state-rollback.md` |
| `varlen-block-sequence-lookup-prefix-sum` | `linear-attention-ssm` | implemented | none | medium | `techniques/linear-attention-ssm/varlen-block-sequence-lookup-prefix-sum.md` |
| `32-bit-index-and-address-arithmetic` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/32-bit-index-and-address-arithmetic.md` |
| `activation-before-weight-flood` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/activation-before-weight-flood.md` |
| `amd-dpp-wave-reductions` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/amd-dpp-wave-reductions.md` |
| `amd-xcd-l2-coherence-and-fence-cost` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/amd-xcd-l2-coherence-and-fence-cost.md` |
| `apple-gpu-minimum-tg-per-core-tail-wave-floor` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/apple-gpu-minimum-tg-per-core-tail-wave-floor.md` |
| `apple-m5-ultra-metal-bandwidth-occupancy-cliff` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/apple-m5-ultra-metal-bandwidth-occupancy-cliff.md` |
| `async-pdl-race-bug-classes` | `low-level-gpu` | reference | none | high | `techniques/low-level-gpu/async-pdl-race-bug-classes.md` |
| `atomics-off-lockstep-path` | `low-level-gpu` | candidate | P2 | medium | `techniques/low-level-gpu/atomics-off-lockstep-path.md` |
| `branch-free-loads-before-branches` | `low-level-gpu` | candidate | P2 | medium | `techniques/low-level-gpu/branch-free-loads-before-branches.md` |
| `cluster-occupancy-query` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/cluster-occupancy-query.md` |
| `cluster-scheduling-policy-spread` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/cluster-scheduling-policy-spread.md` |
| `compile-time-shape-specialization` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/compile-time-shape-specialization.md` |
| `cta-contiguous-weight-ranges` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/cta-contiguous-weight-ranges.md` |
| `cupti-dump-vendor-runtime-kernels` | `low-level-gpu` | reference | none | medium | `techniques/low-level-gpu/cupti-dump-vendor-runtime-kernels.md` |
| `deepgemm-ffma-yield-reuse-interleave` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/deepgemm-ffma-yield-reuse-interleave.md` |
| `elect-sync-single-thread-issue` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/elect-sync-single-thread-issue.md` |
| `force-unroll-keep-arrays-in-registers` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/force-unroll-keep-arrays-in-registers.md` |
| `grid-constant-kernel-params` | `low-level-gpu` | not-applicable | none | medium | `techniques/low-level-gpu/grid-constant-kernel-params.md` |
| `grid-underfill-more-ctas` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/grid-underfill-more-ctas.md` |
| `hand-written-ptx-engine` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/hand-written-ptx-engine.md` |
| `hand-written-sass-kernels` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/hand-written-sass-kernels.md` |
| `hopper-4warp-register-allocation-cliff` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/hopper-4warp-register-allocation-cliff.md` |
| `host-precomputed-magic-division` | `low-level-gpu` | candidate | P3 | medium | `techniques/low-level-gpu/host-precomputed-magic-division.md` |
| `instruction-cache-hot-code-budget` | `low-level-gpu` | candidate | P3 | medium | `techniques/low-level-gpu/instruction-cache-hot-code-budget.md` |
| `l1-prefetch-ahead-packed-weight-rows` | `low-level-gpu` | not-applicable | none | medium | `techniques/low-level-gpu/l1-prefetch-ahead-packed-weight-rows.md` |
| `l2-prefetch-from-preceding-kernel-or-comm-wait` | `low-level-gpu` | rejected | none | medium | `techniques/low-level-gpu/l2-prefetch-from-preceding-kernel-or-comm-wait.md` |
| `l2-weight-prefetch-into-idle-bubbles` | `low-level-gpu` | rejected | none | high | `techniques/low-level-gpu/l2-weight-prefetch-into-idle-bubbles.md` |
| `launch-bounds-register-cap-occupancy` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/launch-bounds-register-cap-occupancy.md` |
| `littles-law-bytes-in-flight-weight-streaming` | `low-level-gpu` | reference | none | high | `techniques/low-level-gpu/littles-law-bytes-in-flight-weight-streaming.md` |
| `load-cache-path-qualifiers` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/load-cache-path-qualifiers.md` |
| `loop-invariant-address-hoisting` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/loop-invariant-address-hoisting.md` |
| `mbarrier-ring-protocol` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/mbarrier-ring-protocol.md` |
| `mbarrier-trywait-timehint-profiling` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/mbarrier-trywait-timehint-profiling.md` |
| `metal-template-cnt-zero-spill-dedup` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/metal-template-cnt-zero-spill-dedup.md` |
| `move-thread-arrays-to-lds-to-avoid-spill` | `low-level-gpu` | implemented | none | medium | `techniques/low-level-gpu/move-thread-arrays-to-lds-to-avoid-spill.md` |
| `nofma-kernel-image-for-ffma-throttled-gpus` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/nofma-kernel-image-for-ffma-throttled-gpus.md` |
| `non-aligned-barrier-for-multi-site-named-barriers` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/non-aligned-barrier-for-multi-site-named-barriers.md` |
| `nvcc-qmma-fp8-gemv-kloop-schedule` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/nvcc-qmma-fp8-gemv-kloop-schedule.md` |
| `opaque-pins-and-warp-uniform-indices` | `low-level-gpu` | candidate | P3 | medium | `techniques/low-level-gpu/opaque-pins-and-warp-uniform-indices.md` |
| `per-block-partials-instead-of-contended-atomics` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/per-block-partials-instead-of-contended-atomics.md` |
| `per-warpgroup-local-stage-sync` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/per-warpgroup-local-stage-sync.md` |
| `pick-list-split-k4-gfx906` | `low-level-gpu` | not-applicable | none | medium | `techniques/low-level-gpu/pick-list-split-k4-gfx906.md` |
| `prebuilt-per-expert-tma-descriptors` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/prebuilt-per-expert-tma-descriptors.md` |
| `probe-kernel-mma-fragment-layout` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/probe-kernel-mma-fragment-layout.md` |
| `producer-warp-load-ownership` | `low-level-gpu` | reference | none | medium | `techniques/low-level-gpu/producer-warp-load-ownership.md` |
| `ptxas-wgmma-serialization-avoidance` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/ptxas-wgmma-serialization-avoidance.md` |
| `relaxed-poll-single-acquire` | `low-level-gpu` | candidate | P2 | medium | `techniques/low-level-gpu/relaxed-poll-single-acquire.md` |
| `release-atomic-instead-of-threadfence` | `low-level-gpu` | candidate | P2 | medium | `techniques/low-level-gpu/release-atomic-instead-of-threadfence.md` |
| `ring-stage-index-and-parity-bookkeeping` | `low-level-gpu` | implemented | none | medium | `techniques/low-level-gpu/ring-stage-index-and-parity-bookkeeping.md` |
| `sass-assembler-construction` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/sass-assembler-construction.md` |
| `sass-listing-and-cubin-patching` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/sass-listing-and-cubin-patching.md` |
| `sass-schedule-mutation-search` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/sass-schedule-mutation-search.md` |
| `sass-scheduler-mined-from-vendor-schedules` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/sass-scheduler-mined-from-vendor-schedules.md` |
| `sector-aware-shared-memory-staging` | `low-level-gpu` | candidate | P3 | medium | `techniques/low-level-gpu/sector-aware-shared-memory-staging.md` |
| `setmaxnreg-producer-consumer-register-split` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/setmaxnreg-producer-consumer-register-split.md` |
| `shared-memory-bank-conflict-avoidance` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/shared-memory-bank-conflict-avoidance.md` |
| `shared-memory-reduction-trailing-barrier` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/shared-memory-reduction-trailing-barrier.md` |
| `single-outer-shared-buffer` | `low-level-gpu` | implemented | none | medium | `techniques/low-level-gpu/single-outer-shared-buffer.md` |
| `sm120-instructions-nvcc-does-not-emit` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/sm120-instructions-nvcc-does-not-emit.md` |
| `sm120-sass-control-code-hazard-model` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/sm120-sass-control-code-hazard-model.md` |
| `sm52-branchless-nvfp4-xmad-dot8` | `low-level-gpu` | not-applicable | none | medium | `techniques/low-level-gpu/sm52-branchless-nvfp4-xmad-dot8.md` |
| `sm52-ptx-dp4a-and-hybrid-mmq` | `low-level-gpu` | implemented | none | medium | `techniques/low-level-gpu/sm52-ptx-dp4a-and-hybrid-mmq.md` |
| `sm70-volta-port-without-cp-async` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/sm70-volta-port-without-cp-async.md` |
| `software-grid-barrier-parity-counters` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/software-grid-barrier-parity-counters.md` |
| `spread-fused-step-and-loads-before-stores` | `low-level-gpu` | candidate | P3 | medium | `techniques/low-level-gpu/spread-fused-step-and-loads-before-stores.md` |
| `stop-ptxas-load-reordering` | `low-level-gpu` | reference | none | medium | `techniques/low-level-gpu/stop-ptxas-load-reordering.md` |
| `template-trip-count-instead-of-predicated-mma` | `low-level-gpu` | candidate | P2 | medium | `techniques/low-level-gpu/template-trip-count-instead-of-predicated-mma.md` |
| `tma-copy-granularity-cost` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/tma-copy-granularity-cost.md` |
| `tma-descriptor-and-alignment-pitfalls` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/tma-descriptor-and-alignment-pitfalls.md` |
| `tpc-pairing-load-combining` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/tpc-pairing-load-combining.md` |
| `typed-rust-kernels-cuda-oxide` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/typed-rust-kernels-cuda-oxide.md` |
| `unrolled-strided-vocab-loops-batched-loads` | `low-level-gpu` | candidate | P1 | high | `techniques/low-level-gpu/unrolled-strided-vocab-loops-batched-loads.md` |
| `vector-width-global-accesses` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/vector-width-global-accesses.md` |
| `warp-specialized-attention-producer` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/warp-specialized-attention-producer.md` |
| `waves-per-eu-vgpr-ceiling-gfx906` | `low-level-gpu` | implemented | none | high | `techniques/low-level-gpu/waves-per-eu-vgpr-ceiling-gfx906.md` |
| `wgmma-rs-vs-ss-small-n` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/wgmma-rs-vs-ss-small-n.md` |
| `write-combined-host-store-coalescing` | `low-level-gpu` | not-applicable | none | high | `techniques/low-level-gpu/write-combined-host-store-coalescing.md` |
| `aa-calibrated-keep-rule` | `methodology` | candidate | P2 | high | `techniques/methodology/aa-calibrated-keep-rule.md` |
| `ab-harness-build-isolation` | `methodology` | reference | none | medium | `techniques/methodology/ab-harness-build-isolation.md` |
| `achievable-rate-reference-microbenchmarks` | `methodology` | reference | none | medium | `techniques/methodology/achievable-rate-reference-microbenchmarks.md` |
| `adapter-overlay-reference-parity` | `methodology` | not-applicable | none | medium | `techniques/methodology/adapter-overlay-reference-parity.md` |
| `adopt-compose-public-kernels-per-shape` | `methodology` | reference | none | medium | `techniques/methodology/adopt-compose-public-kernels-per-shape.md` |
| `agent-coding-gauntlet-e2e` | `methodology` | implemented | none | high | `techniques/methodology/agent-coding-gauntlet-e2e.md` |
| `agent-search-diversity-anti-stall` | `methodology` | reference | none | medium | `techniques/methodology/agent-search-diversity-anti-stall.md` |
| `agent-team-organization` | `methodology` | reference | none | medium | `techniques/methodology/agent-team-organization.md` |
| `ar-pillar-and-host-bit-gate` | `methodology` | reference | none | medium | `techniques/methodology/ar-pillar-and-host-bit-gate.md` |
| `audit-stock-sglang-levers` | `methodology` | reference | none | medium | `techniques/methodology/audit-stock-sglang-levers.md` |
| `avoid-unlicensed-nvidia-re-dumps` | `methodology` | reference | none | medium | `techniques/methodology/avoid-unlicensed-nvidia-re-dumps.md` |
| `batch-invariance-score-test` | `methodology` | implemented | none | high | `techniques/methodology/batch-invariance-score-test.md` |
| `binary-image-parity-harness` | `methodology` | not-applicable | none | medium | `techniques/methodology/binary-image-parity-harness.md` |
| `bitwise-exact-switch-sets` | `methodology` | reference | none | medium | `techniques/methodology/bitwise-exact-switch-sets.md` |
| `box-vs-judge-hardware-parity` | `methodology` | reference | none | medium | `techniques/methodology/box-vs-judge-hardware-parity.md` |
| `competitor-engine-mining` | `methodology` | reference | none | medium | `techniques/methodology/competitor-engine-mining.md` |
| `consolidate-agent-evolved-kernel-file` | `methodology` | reference | none | medium | `techniques/methodology/consolidate-agent-evolved-kernel-file.md` |
| `contest-process-lessons` | `methodology` | reference | none | medium | `techniques/methodology/contest-process-lessons.md` |
| `contest-rules-gray-area-review` | `methodology` | reference | none | medium | `techniques/methodology/contest-rules-gray-area-review.md` |
| `correctness-soak-failure-rate` | `methodology` | candidate | P2 | medium | `techniques/methodology/correctness-soak-failure-rate.md` |
| `cross-gpu-pingpong-topology-probe` | `methodology` | not-applicable | none | medium | `techniques/methodology/cross-gpu-pingpong-topology-probe.md` |
| `cross-publisher-eval-scale-normalization` | `methodology` | candidate | P2 | high | `techniques/methodology/cross-publisher-eval-scale-normalization.md` |
| `dead-end-map-of-killed-levers` | `methodology` | reference | none | medium | `techniques/methodology/dead-end-map-of-killed-levers.md` |
| `draft-model-compatibility-audit` | `methodology` | candidate | P3 | medium | `techniques/methodology/draft-model-compatibility-audit.md` |
| `drafter-only-changes-under-greedy-verify` | `methodology` | reference | none | medium | `techniques/methodology/drafter-only-changes-under-greedy-verify.md` |
| `early-eot-output-gate` | `methodology` | candidate | P2 | high | `techniques/methodology/early-eot-output-gate.md` |
| `env-toggled-per-phase-engine-profiler` | `methodology` | reference | none | medium | `techniques/methodology/env-toggled-per-phase-engine-profiler.md` |
| `ep-straggler-wait-disguised-as-nccl-allreduce` | `methodology` | not-applicable | none | medium | `techniques/methodology/ep-straggler-wait-disguised-as-nccl-allreduce.md` |
| `exclusive-gpu-lock-idle-check` | `methodology` | reference | none | medium | `techniques/methodology/exclusive-gpu-lock-idle-check.md` |
| `exhaustive-search-minimal-decoder` | `methodology` | not-applicable | none | medium | `techniques/methodology/exhaustive-search-minimal-decoder.md` |
| `fair-cross-engine-benchmark-config` | `methodology` | reference | none | medium | `techniques/methodology/fair-cross-engine-benchmark-config.md` |
| `fast-remote-kernel-iteration-loop` | `methodology` | reference | none | medium | `techniques/methodology/fast-remote-kernel-iteration-loop.md` |
| `fitted-step-time-cross-hardware-cost-model` | `methodology` | reference | none | medium | `techniques/methodology/fitted-step-time-cross-hardware-cost-model.md` |
| `fixed-clock-ncu-replay-timing` | `methodology` | not-applicable | none | medium | `techniques/methodology/fixed-clock-ncu-replay-timing.md` |
| `fixed-cost-decomposition-streaming-kernel` | `methodology` | reference | none | medium | `techniques/methodology/fixed-cost-decomposition-streaming-kernel.md` |
| `gdn-output-gate-type-from-checkpoint` | `methodology` | candidate | P2 | high | `techniques/methodology/gdn-output-gate-type-from-checkpoint.md` |
| `github-activity-deleted-branch-recovery` | `methodology` | not-applicable | none | medium | `techniques/methodology/github-activity-deleted-branch-recovery.md` |
| `golden-reference-kernel-parity-gates` | `methodology` | implemented | none | high | `techniques/methodology/golden-reference-kernel-parity-gates.md` |
| `gpu-power-cap-throttles-microbenchmarks` | `methodology` | reference | none | medium | `techniques/methodology/gpu-power-cap-throttles-microbenchmarks.md` |
| `hand-sass-headroom-gate` | `methodology` | not-applicable | none | medium | `techniques/methodology/hand-sass-headroom-gate.md` |
| `hardware-fixed-cost-constant-tables` | `methodology` | reference | none | medium | `techniques/methodology/hardware-fixed-cost-constant-tables.md` |
| `head-to-head-baseline-engines` | `methodology` | reference | none | medium | `techniques/methodology/head-to-head-baseline-engines.md` |
| `higher-bpw-vs-faster-lowbpw-matched-comparison` | `methodology` | candidate | P3 | medium | `techniques/methodology/higher-bpw-vs-faster-lowbpw-matched-comparison.md` |
| `host-launch-bound-diagnosis` | `methodology` | reference | none | medium | `techniques/methodology/host-launch-bound-diagnosis.md` |
| `idle-dram-gap-map-knockout` | `methodology` | reference | none | medium | `techniques/methodology/idle-dram-gap-map-knockout.md` |
| `impossible-max-model-len-memory-probe` | `methodology` | not-applicable | none | medium | `techniques/methodology/impossible-max-model-len-memory-probe.md` |
| `in-kernel-globaltimer-phase-stamps` | `methodology` | reference | none | medium | `techniques/methodology/in-kernel-globaltimer-phase-stamps.md` |
| `independent-critics-before-code` | `methodology` | reference | none | medium | `techniques/methodology/independent-critics-before-code.md` |
| `interleaved-paired-ab-order-swap` | `methodology` | implemented | none | high | `techniques/methodology/interleaved-paired-ab-order-swap.md` |
| `judge-clone-safe-prepared-state` | `methodology` | not-applicable | none | medium | `techniques/methodology/judge-clone-safe-prepared-state.md` |
| `judge-contract-model` | `methodology` | not-applicable | none | medium | `techniques/methodology/judge-contract-model.md` |
| `judge-faithful-timing-replica` | `methodology` | reference | none | medium | `techniques/methodology/judge-faithful-timing-replica.md` |
| `l2-cold-weight-rotation-benchmarks` | `methodology` | reference | none | medium | `techniques/methodology/l2-cold-weight-rotation-benchmarks.md` |
| `l2-prefetch-survival-microbenchmark` | `methodology` | reference | none | medium | `techniques/methodology/l2-prefetch-survival-microbenchmark.md` |
| `lab-to-engine-transfer-pitfalls` | `methodology` | reference | none | medium | `techniques/methodology/lab-to-engine-transfer-pitfalls.md` |
| `latency-budget-atom-balance` | `methodology` | reference | none | medium | `techniques/methodology/latency-budget-atom-balance.md` |
| `ledger-audit-against-receipts` | `methodology` | reference | none | medium | `techniques/methodology/ledger-audit-against-receipts.md` |
| `local-judge-replica` | `methodology` | not-applicable | none | medium | `techniques/methodology/local-judge-replica.md` |
| `lossless-codec-exactness-gates` | `methodology` | implemented | none | high | `techniques/methodology/lossless-codec-exactness-gates.md` |
| `megakernel-launch-gap-headroom-bound` | `methodology` | reference | none | medium | `techniques/methodology/megakernel-launch-gap-headroom-bound.md` |
| `memory-placement-timing-noise` | `methodology` | reference | none | medium | `techniques/methodology/memory-placement-timing-noise.md` |
| `mtp-input-contract-oracle-check` | `methodology` | implemented | none | high | `techniques/methodology/mtp-input-contract-oracle-check.md` |
| `multi-gpu-topology-porting-map` | `methodology` | not-applicable | none | medium | `techniques/methodology/multi-gpu-topology-porting-map.md` |
| `ncu-executed-instruction-census` | `methodology` | not-applicable | none | medium | `techniques/methodology/ncu-executed-instruction-census.md` |
| `noise-injection-error-probes` | `methodology` | candidate | P3 | medium | `techniques/methodology/noise-injection-error-probes.md` |
| `nsys-graph-node-hotspot-ranking` | `methodology` | reference | none | medium | `techniques/methodology/nsys-graph-node-hotspot-ranking.md` |
| `occupancy-conditioned-cycle-statistic` | `methodology` | reference | none | medium | `techniques/methodology/occupancy-conditioned-cycle-statistic.md` |
| `offline-expert-placement-estimate-test` | `methodology` | reference | none | medium | `techniques/methodology/offline-expert-placement-estimate-test.md` |
| `parameter-autotune-search-loop` | `methodology` | reference | none | medium | `techniques/methodology/parameter-autotune-search-loop.md` |
| `per-weight-instruction-budget` | `methodology` | reference | none | medium | `techniques/methodology/per-weight-instruction-budget.md` |
| `perf-regression-check-per-gpu-baselines` | `methodology` | candidate | P2 | high | `techniques/methodology/perf-regression-check-per-gpu-baselines.md` |
| `perturbation-slope-binding-resource` | `methodology` | reference | none | medium | `techniques/methodology/perturbation-slope-binding-resource.md` |
| `pin-prepare-time-autotune-choices` | `methodology` | implemented | none | high | `techniques/methodology/pin-prepare-time-autotune-choices.md` |
| `position-bucketed-long-context-kl` | `methodology` | candidate | P2 | medium | `techniques/methodology/position-bucketed-long-context-kl.md` |
| `predict-confirm-kill-lever-budget` | `methodology` | reference | none | medium | `techniques/methodology/predict-confirm-kill-lever-budget.md` |
| `prefill-glue-byte-floor-audit` | `methodology` | reference | none | medium | `techniques/methodology/prefill-glue-byte-floor-audit.md` |
| `price-moe-floor-from-timed-routing-bytes` | `methodology` | reference | none | medium | `techniques/methodology/price-moe-floor-from-timed-routing-bytes.md` |
| `profile-on-real-hardware-first` | `methodology` | reference | none | medium | `techniques/methodology/profile-on-real-hardware-first.md` |
| `public-source-watch-research-rotation` | `methodology` | reference | none | medium | `techniques/methodology/public-source-watch-research-rotation.md` |
| `r2-hydrated-ephemeral-gpu-jobs` | `methodology` | not-applicable | none | medium | `techniques/methodology/r2-hydrated-ephemeral-gpu-jobs.md` |
| `reasoning-length-overthinking-metric` | `methodology` | candidate | P3 | medium | `techniques/methodology/reasoning-length-overthinking-metric.md` |
| `reference-engine-numerics-and-byte-accounting` | `methodology` | reference | none | medium | `techniques/methodology/reference-engine-numerics-and-byte-accounting.md` |
| `reproducible-box-rehydration` | `methodology` | reference | none | medium | `techniques/methodology/reproducible-box-rehydration.md` |
| `retro-prediction-ledger-assumption-citations` | `methodology` | reference | none | medium | `techniques/methodology/retro-prediction-ledger-assumption-citations.md` |
| `roofline-bytes-per-token-decode-model` | `methodology` | reference | none | medium | `techniques/methodology/roofline-bytes-per-token-decode-model.md` |
| `runtime-kernel-image-swap` | `methodology` | reference | none | medium | `techniques/methodology/runtime-kernel-image-swap.md` |
| `sass-resource-build-gate` | `methodology` | reference | none | medium | `techniques/methodology/sass-resource-build-gate.md` |
| `score-priced-per-shape-targets` | `methodology` | reference | none | medium | `techniques/methodology/score-priced-per-shape-targets.md` |
| `server-reuse-persistent-jit-caches` | `methodology` | implemented | none | high | `techniques/methodology/server-reuse-persistent-jit-caches.md` |
| `server-side-eval-endpoints` | `methodology` | candidate | P3 | medium | `techniques/methodology/server-side-eval-endpoints.md` |
| `serving-throughput-accounting-rules` | `methodology` | reference | none | medium | `techniques/methodology/serving-throughput-accounting-rules.md` |
| `serving-workload-timing-model-lever-pricing` | `methodology` | reference | none | medium | `techniques/methodology/serving-workload-timing-model-lever-pricing.md` |
| `speculation-upside-oracle` | `methodology` | implemented | none | high | `techniques/methodology/speculation-upside-oracle.md` |
| `speculative-benchmark-normalization` | `methodology` | implemented | none | high | `techniques/methodology/speculative-benchmark-normalization.md` |
| `speed-of-light-ceiling-audit` | `methodology` | reference | none | medium | `techniques/methodology/speed-of-light-ceiling-audit.md` |
| `staged-fail-fast-gpu-rental` | `methodology` | reference | none | medium | `techniques/methodology/staged-fail-fast-gpu-rental.md` |
| `steady-state-median-step-reporting` | `methodology` | reference | none | medium | `techniques/methodology/steady-state-median-step-reporting.md` |
| `step-decomposition-vs-floors` | `methodology` | reference | none | medium | `techniques/methodology/step-decomposition-vs-floors.md` |
| `stock-serving-bottleneck-profile` | `methodology` | reference | none | medium | `techniques/methodology/stock-serving-bottleneck-profile.md` |
| `submission-size-dead-code-pruning` | `methodology` | not-applicable | none | medium | `techniques/methodology/submission-size-dead-code-pruning.md` |
| `sync-primitive-edge-cost-microbenchmarks` | `methodology` | reference | none | medium | `techniques/methodology/sync-primitive-edge-cost-microbenchmarks.md` |
| `synthetic-floor-kernel-trellis-decode` | `methodology` | not-applicable | none | medium | `techniques/methodology/synthetic-floor-kernel-trellis-decode.md` |
| `task-eval-vs-hosted-paired-significance` | `methodology` | candidate | P3 | medium | `techniques/methodology/task-eval-vs-hosted-paired-significance.md` |
| `teacher-forced-ab-decode-timing` | `methodology` | implemented | none | high | `techniques/methodology/teacher-forced-ab-decode-timing.md` |
| `teacher-forced-reference-accuracy` | `methodology` | implemented | none | high | `techniques/methodology/teacher-forced-reference-accuracy.md` |
| `teacher-logit-kl-quality-gate` | `methodology` | implemented | none | high | `techniques/methodology/teacher-logit-kl-quality-gate.md` |
| `teacher-mass-masked-kl-buckets` | `methodology` | candidate | P3 | medium | `techniques/methodology/teacher-mass-masked-kl-buckets.md` |
| `tensor-core-mma-microbenchmarks` | `methodology` | reference | none | medium | `techniques/methodology/tensor-core-mma-microbenchmarks.md` |
| `timing-only-skeleton-bound-experiments` | `methodology` | reference | none | medium | `techniques/methodology/timing-only-skeleton-bound-experiments.md` |
| `tiny-synthetic-model-test-rigs` | `methodology` | implemented | none | high | `techniques/methodology/tiny-synthetic-model-test-rigs.md` |
| `trajectory-gate-bit-exact-ab-comparison` | `methodology` | implemented | none | high | `techniques/methodology/trajectory-gate-bit-exact-ab-comparison.md` |
| `verifier-gated-agent-hill-climb-harness` | `methodology` | reference | none | medium | `techniques/methodology/verifier-gated-agent-hill-climb-harness.md` |
| `verify-emitted-code-before-inferring` | `methodology` | implemented | none | high | `techniques/methodology/verify-emitted-code-before-inferring.md` |
| `whole-layer-component-kernel-integration` | `methodology` | reference | none | medium | `techniques/methodology/whole-layer-component-kernel-integration.md` |
| `work-conserving-sm-packing-bound` | `methodology` | reference | none | medium | `techniques/methodology/work-conserving-sm-packing-bound.md` |
| `approximate-late-layer-state-long-prompts` | `model-specific` | candidate | P3 | low | `techniques/model-specific/approximate-late-layer-state-long-prompts.md` |
| `asr-input-from-post-dsp-stream` | `model-specific` | not-applicable | none | high | `techniques/model-specific/asr-input-from-post-dsp-stream.md` |
| `cuda-graph-streaming-audio-codec` | `model-specific` | candidate | P3 | medium | `techniques/model-specific/cuda-graph-streaming-audio-codec.md` |
| `dual-3090-hybrid-moe-deployment-recipe` | `model-specific` | not-applicable | none | high | `techniques/model-specific/dual-3090-hybrid-moe-deployment-recipe.md` |
| `duplex-speech-resumable-engine-request` | `model-specific` | candidate | P3 | low | `techniques/model-specific/duplex-speech-resumable-engine-request.md` |
| `engram-prefill-chunk-dedup-and-prefetch` | `model-specific` | candidate | P2 | medium | `techniques/model-specific/engram-prefill-chunk-dedup-and-prefetch.md` |
| `external-llm-tokens-into-duplex-speech-model` | `model-specific` | not-applicable | none | high | `techniques/model-specific/external-llm-tokens-into-duplex-speech-model.md` |
| `fp8-block-scale-dequant-reference-pitfall` | `model-specific` | reference | none | medium | `techniques/model-specific/fp8-block-scale-dequant-reference-pitfall.md` |
| `full-duplex-speech-lm-summed-streams` | `model-specific` | not-applicable | none | medium | `techniques/model-specific/full-duplex-speech-lm-summed-streams.md` |
| `hyper-connection-fusion` | `model-specific` | implemented | none | high | `techniques/model-specific/hyper-connection-fusion.md` |
| `hyper-connection-redundant-work-elimination` | `model-specific` | implemented | none | medium | `techniques/model-specific/hyper-connection-redundant-work-elimination.md` |
| `hyper-connection-sinkhorn-mix-kernels` | `model-specific` | not-applicable | none | high | `techniques/model-specific/hyper-connection-sinkhorn-mix-kernels.md` |
| `learned-prefill-context-compression` | `model-specific` | rejected | none | high | `techniques/model-specific/learned-prefill-context-compression.md` |
| `live-streaming-asr-decoding` | `model-specific` | candidate | P3 | medium | `techniques/model-specific/live-streaming-asr-decoding.md` |
| `looped-recurrent-depth-inference` | `model-specific` | rejected | none | high | `techniques/model-specific/looped-recurrent-depth-inference.md` |
| `low-rank-hyper-connection-tensor-core-kernels` | `model-specific` | candidate | P2 | medium | `techniques/model-specific/low-rank-hyper-connection-tensor-core-kernels.md` |
| `native-vision-tower-mrope` | `model-specific` | implemented | none | high | `techniques/model-specific/native-vision-tower-mrope.md` |
| `ngram-embedding-table-off-gpu-async-row-gather` | `model-specific` | implemented | none | high | `techniques/model-specific/ngram-embedding-table-off-gpu-async-row-gather.md` |
| `ngram-embedding-table-quantization` | `model-specific` | implemented | none | high | `techniques/model-specific/ngram-embedding-table-quantization.md` |
| `persistent-pinned-engram-gather-threads` | `model-specific` | candidate | P3 | low | `techniques/model-specific/persistent-pinned-engram-gather-threads.md` |
| `ple-gate-and-dilated-conv-on-gpu` | `model-specific` | implemented | none | high | `techniques/model-specific/ple-gate-and-dilated-conv-on-gpu.md` |
| `qwen-sparse-attention-qsa` | `model-specific` | implemented | none | high | `techniques/model-specific/qwen-sparse-attention-qsa.md` |
| `runtime-control-vector-steering` | `model-specific` | candidate | P3 | low | `techniques/model-specific/runtime-control-vector-steering.md` |
| `undo-gguf-gdn-conventions-at-load` | `model-specific` | implemented | none | high | `techniques/model-specific/undo-gguf-gdn-conventions-at-load.md` |
| `weight-delta-svd-rank-analysis` | `model-specific` | reference | none | high | `techniques/model-specific/weight-delta-svd-rank-analysis.md` |
| `adaptive-gpu-expert-cache` | `moe` | not-applicable | none | high | `techniques/moe/adaptive-gpu-expert-cache.md` |
| `bulk-reduce-topk-combine` | `moe` | not-applicable | none | high | `techniques/moe/bulk-reduce-topk-combine.md` |
| `cpu-gpu-split-of-ram-resident-experts` | `moe` | not-applicable | none | high | `techniques/moe/cpu-gpu-split-of-ram-resident-experts.md` |
| `cuda-core-route-gemv-small-t-moe` | `moe` | implemented | none | medium | `techniques/moe/cuda-core-route-gemv-small-t-moe.md` |
| `decode-once-rs-wgmma-expert-weights` | `moe` | not-applicable | none | high | `techniques/moe/decode-once-rs-wgmma-expert-weights.md` |
| `deepep-low-latency-dispatch-combine` | `moe` | not-applicable | none | high | `techniques/moe/deepep-low-latency-dispatch-combine.md` |
| `deepgemm-masked-grouped-gemm-topk-slots` | `moe` | candidate | P3 | medium | `techniques/moe/deepgemm-masked-grouped-gemm-topk-slots.md` |
| `dense-per-expert-host-dispatch-tables` | `moe` | not-applicable | none | high | `techniques/moe/dense-per-expert-host-dispatch-tables.md` |
| `device-side-counting-sort-route-grouping` | `moe` | implemented | none | high | `techniques/moe/device-side-counting-sort-route-grouping.md` |
| `distance-decaying-asymmetric-draft-moe-safehighk` | `moe` | candidate | P3 | medium | `techniques/moe/distance-decaying-asymmetric-draft-moe-safehighk.md` |
| `dp4a-int8-expert-kernels` | `moe` | implemented | none | high | `techniques/moe/dp4a-int8-expert-kernels.md` |
| `ds4-vram-lru-expert-streaming` | `moe` | not-applicable | none | high | `techniques/moe/ds4-vram-lru-expert-streaming.md` |
| `early-expert-weight-tma-before-routing` | `moe` | not-applicable | none | high | `techniques/moe/early-expert-weight-tma-before-routing.md` |
| `eplb-live-routing-placement-rebalance` | `moe` | not-applicable | none | high | `techniques/moe/eplb-live-routing-placement-rebalance.md` |
| `expert-deferral-one-layer-late` | `moe` | not-applicable | none | high | `techniques/moe/expert-deferral-one-layer-late.md` |
| `expert-gemv-constant-addresses-prefetch-depth` | `moe` | implemented | none | medium | `techniques/moe/expert-gemv-constant-addresses-prefetch-depth.md` |
| `expert-tp-post-norm-combine-traffic-cliff` | `moe` | not-applicable | none | high | `techniques/moe/expert-tp-post-norm-combine-traffic-cliff.md` |
| `fused-moe-combine-finalize` | `moe` | implemented | none | high | `techniques/moe/fused-moe-combine-finalize.md` |
| `fused-moe-routing-dispatch-chain` | `moe` | implemented | none | medium | `techniques/moe/fused-moe-routing-dispatch-chain.md` |
| `fused-router-topk-publish` | `moe` | implemented | none | high | `techniques/moe/fused-router-topk-publish.md` |
| `gate-up-minimum-waves-gfx906` | `moe` | implemented | none | medium | `techniques/moe/gate-up-minimum-waves-gfx906.md` |
| `gemm1-gemm2-readiness-signaling` | `moe` | not-applicable | none | high | `techniques/moe/gemm1-gemm2-readiness-signaling.md` |
| `graph-safe-custom-w4a16-expert-kernel` | `moe` | implemented | none | high | `techniques/moe/graph-safe-custom-w4a16-expert-kernel.md` |
| `grouped-nvfp4-w4a16-prefill-moe-gemm` | `moe` | implemented | none | medium | `techniques/moe/grouped-nvfp4-w4a16-prefill-moe-gemm.md` |
| `group-up-dependency-depth` | `moe` | reference | none | medium | `techniques/moe/group-up-dependency-depth.md` |
| `heaviest-first-atomic-moe-work-queue` | `moe` | candidate | P2 | medium | `techniques/moe/heaviest-first-atomic-moe-work-queue.md` |
| `hot-expert-grid-split` | `moe` | implemented | none | high | `techniques/moe/hot-expert-grid-split.md` |
| `in-gemm-routing-no-prep-kernel` | `moe` | implemented | none | medium | `techniques/moe/in-gemm-routing-no-prep-kernel.md` |
| `last-arriver-fused-moe-finalize` | `moe` | not-applicable | none | high | `techniques/moe/last-arriver-fused-moe-finalize.md` |
| `library-fused-moe-kernel-baselines` | `moe` | reference | none | high | `techniques/moe/library-fused-moe-kernel-baselines.md` |
| `locality-aware-moe-split-k` | `moe` | not-applicable | none | medium | `techniques/moe/locality-aware-moe-split-k.md` |
| `marlin-moe-tuning` | `moe` | implemented | none | medium | `techniques/moe/marlin-moe-tuning.md` |
| `miss-burst-adaptive-swap-budget` | `moe` | not-applicable | none | high | `techniques/moe/miss-burst-adaptive-swap-budget.md` |
| `moe-expert-output-transport-on-copy-engines` | `moe` | not-applicable | none | high | `techniques/moe/moe-expert-output-transport-on-copy-engines.md` |
| `moe-expert-split-across-gpus` | `moe` | not-applicable | none | high | `techniques/moe/moe-expert-split-across-gpus.md` |
| `moe-last-wave-tail-splitting` | `moe` | not-applicable | none | high | `techniques/moe/moe-last-wave-tail-splitting.md` |
| `monomoe-weight-major-persistent-moe` | `moe` | not-applicable | none | high | `techniques/moe/monomoe-weight-major-persistent-moe.md` |
| `mtp-head-expert-placement` | `moe` | not-applicable | none | high | `techniques/moe/mtp-head-expert-placement.md` |
| `multi-gpu-tiered-expert-placement` | `moe` | not-applicable | none | high | `techniques/moe/multi-gpu-tiered-expert-placement.md` |
| `multi-token-router-normalization-race` | `moe` | implemented | none | high | `techniques/moe/multi-token-router-normalization-race.md` |
| `online-learned-expert-tiering` | `moe` | not-applicable | none | high | `techniques/moe/online-learned-expert-tiering.md` |
| `overlapped-expert-cache-swap-timing` | `moe` | not-applicable | none | high | `techniques/moe/overlapped-expert-cache-swap-timing.md` |
| `pad-aware-moe-reduce-under-ep` | `moe` | not-applicable | none | high | `techniques/moe/pad-aware-moe-reduce-under-ep.md` |
| `per-expert-token-tile-selection` | `moe` | candidate | P2 | medium | `techniques/moe/per-expert-token-tile-selection.md` |
| `persistent-two-phase-single-launch-moe` | `moe` | implemented | none | medium | `techniques/moe/persistent-two-phase-single-launch-moe.md` |
| `per-step-expert-replica-assignment` | `moe` | not-applicable | none | high | `techniques/moe/per-step-expert-replica-assignment.md` |
| `placement-plan-is-a-numeric-decision` | `moe` | not-applicable | none | high | `techniques/moe/placement-plan-is-a-numeric-decision.md` |
| `predictive-expert-prefetch` | `moe` | not-applicable | none | high | `techniques/moe/predictive-expert-prefetch.md` |
| `readiness-ordered-phase-b-scheduling` | `moe` | not-applicable | none | high | `techniques/moe/readiness-ordered-phase-b-scheduling.md` |
| `reap-expert-pruning` | `moe` | not-applicable | none | high | `techniques/moe/reap-expert-pruning.md` |
| `relu2-sparse-column-major-w2-prefetch-trap` | `moe` | reference | none | high | `techniques/moe/relu2-sparse-column-major-w2-prefetch-trap.md` |
| `router-bias-toward-resident-experts` | `moe` | not-applicable | none | high | `techniques/moe/router-bias-toward-resident-experts.md` |
| `route-table-bank-conflict-padding` | `moe` | not-applicable | none | high | `techniques/moe/route-table-bank-conflict-padding.md` |
| `route-tail-skip-missed-experts` | `moe` | not-applicable | none | high | `techniques/moe/route-tail-skip-missed-experts.md` |
| `routing-precision-changes-expert-load` | `moe` | reference | none | high | `techniques/moe/routing-precision-changes-expert-load.md` |
| `shortcut-moe-mixer-concurrency-metal` | `moe` | candidate | P3 | medium | `techniques/moe/shortcut-moe-mixer-concurrency-metal.md` |
| `size-dispatched-moe-paths` | `moe` | implemented | none | high | `techniques/moe/size-dispatched-moe-paths.md` |
| `skinny-moe-weight-ring-tuning` | `moe` | not-applicable | none | high | `techniques/moe/skinny-moe-weight-ring-tuning.md` |
| `split-i-fused-moe` | `moe` | not-applicable | none | high | `techniques/moe/split-i-fused-moe.md` |
| `stream-k-weight-streaming-moe` | `moe` | candidate | P3 | medium | `techniques/moe/stream-k-weight-streaming-moe.md` |
| `tma-multicast-moe-operands` | `moe` | not-applicable | none | high | `techniques/moe/tma-multicast-moe-operands.md` |
| `token-count-bucketed-expert-kernels` | `moe` | implemented | none | medium | `techniques/moe/token-count-bucketed-expert-kernels.md` |
| `unique-expert-dedup-token-grouping` | `moe` | implemented | none | high | `techniques/moe/unique-expert-dedup-token-grouping.md` |
| `verify-consensus-singleton-tail-pruning` | `moe` | candidate | P3 | medium | `techniques/moe/verify-consensus-singleton-tail-pruning.md` |
| `verify-pass-expert-gemv-tuning` | `moe` | candidate | P3 | medium | `techniques/moe/verify-pass-expert-gemv-tuning.md` |
| `warpgroup-pingpong-moe-gemm` | `moe` | not-applicable | none | high | `techniques/moe/warpgroup-pingpong-moe-gemm.md` |
| `warp-owned-k-slice-gemv-moe-t1` | `moe` | implemented | none | medium | `techniques/moe/warp-owned-k-slice-gemv-moe-t1.md` |
| `warp-top-k-expert-router` | `moe` | implemented | none | high | `techniques/moe/warp-top-k-expert-router.md` |
| `allgather-weight-shards-instead-of-reduce-scatter` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/allgather-weight-shards-instead-of-reduce-scatter.md` |
| `allreduce-read-result-in-workspace` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/allreduce-read-result-in-workspace.md` |
| `asymmetric-pch-pcie-tp2-wire-ceiling-findings` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/asymmetric-pch-pcie-tp2-wire-ceiling-findings.md` |
| `column-split-small-projections-across-tp-ranks` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/column-split-small-projections-across-tp-ranks.md` |
| `comm-compute-overlap-prior-art` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/comm-compute-overlap-prior-art.md` |
| `compressed-activation-exchange-over-pcie` | `multi-gpu` | candidate | P3 | high | `techniques/multi-gpu/compressed-activation-exchange-over-pcie.md` |
| `copy-engine-allgather-overlapped-with-shard-gemm` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/copy-engine-allgather-overlapped-with-shard-gemm.md` |
| `cross-device-copy-ordering` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/cross-device-copy-ordering.md` |
| `cublas-second-gpu-handle-init` | `multi-gpu` | reference | none | medium | `techniques/multi-gpu/cublas-second-gpu-handle-init.md` |
| `custom-allreduce-size-threshold-tuning` | `multi-gpu` | reference | none | medium | `techniques/multi-gpu/custom-allreduce-size-threshold-tuning.md` |
| `device-initiated-expert-pair-push-combine` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/device-initiated-expert-pair-push-combine.md` |
| `dgx1-hybrid-cube-topology-collectives` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/dgx1-hybrid-cube-topology-collectives.md` |
| `distributed-rank-divergence-hang-traps` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/distributed-rank-divergence-hang-traps.md` |
| `dp-attention-ep-moe-allgather-alltoall` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/dp-attention-ep-moe-allgather-alltoall.md` |
| `drafter-projection-tp-sp-sharding` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/drafter-projection-tp-sp-sharding.md` |
| `dual-gpu-per-token-bubble-scheduling` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/dual-gpu-per-token-bubble-scheduling.md` |
| `early-allgather-on-comm-stream` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/early-allgather-on-comm-stream.md` |
| `ep-all-to-all-vs-allgather` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/ep-all-to-all-vs-allgather.md` |
| `equalize-verify-tokens-across-dp-gpus` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/equalize-verify-tokens-across-dp-gpus.md` |
| `expert-tensor-parallelism` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/expert-tensor-parallelism.md` |
| `flag-in-data-small-allreduce-ll-lamport` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/flag-in-data-small-allreduce-ll-lamport.md` |
| `fused-matmul-reduce-scatter` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/fused-matmul-reduce-scatter.md` |
| `gemm-epilogue-writes-into-peer-comm-buffers` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/gemm-epilogue-writes-into-peer-comm-buffers.md` |
| `green-context-dispatch-partition` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/green-context-dispatch-partition.md` |
| `head-parallel-attention-mode` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/head-parallel-attention-mode.md` |
| `host-summed-tp-allreduce` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/host-summed-tp-allreduce.md` |
| `hybrid-dense-ce-sparse-sm-expert-input-push` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/hybrid-dense-ce-sparse-sm-expert-input-push.md` |
| `hybrid-dual-resident-pp2-prefill-tp2-decode` | `multi-gpu` | candidate | P3 | high | `techniques/multi-gpu/hybrid-dual-resident-pp2-prefill-tp2-decode.md` |
| `lock-free-cross-gpu-handoff-mapped-host-wait-value` | `multi-gpu` | candidate | P3 | high | `techniques/multi-gpu/lock-free-cross-gpu-handoff-mapped-host-wait-value.md` |
| `lossless-activation-compression-for-collectives` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/lossless-activation-compression-for-collectives.md` |
| `nccl-free-allreduce-via-mapped-host-memory` | `multi-gpu` | candidate | P2 | high | `techniques/multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md` |
| `nvlink-topology-verification-on-rentals` | `multi-gpu` | reference | none | medium | `techniques/multi-gpu/nvlink-topology-verification-on-rentals.md` |
| `nvls-multimem-collectives` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/nvls-multimem-collectives.md` |
| `output-head-row-split-under-tp` | `multi-gpu` | candidate | P3 | high | `techniques/multi-gpu/output-head-row-split-under-tp.md` |
| `pipeline-parallel-layer-split` | `multi-gpu` | candidate | P3 | high | `techniques/multi-gpu/pipeline-parallel-layer-split.md` |
| `prefill-helper-experts-p2p` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/prefill-helper-experts-p2p.md` |
| `q4-0-tp2-exchange-speculative-acceptance-tradeoff` | `multi-gpu` | reference | none | high | `techniques/multi-gpu/q4-0-tp2-exchange-speculative-acceptance-tradeoff.md` |
| `replicated-oproj-idle-swa-kv-trade` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/replicated-oproj-idle-swa-kv-trade.md` |
| `sequence-parallel-layernorm-rs-ag` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/sequence-parallel-layernorm-rs-ag.md` |
| `sharded-lm-head-post-copy-scheduler-fence` | `multi-gpu` | candidate | P3 | high | `techniques/multi-gpu/sharded-lm-head-post-copy-scheduler-fence.md` |
| `shared-expert-overlap-with-cross-gpu-hop` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/shared-expert-overlap-with-cross-gpu-hop.md` |
| `slow-pcie-slot-second-gpu-options` | `multi-gpu` | reference | none | medium | `techniques/multi-gpu/slow-pcie-slot-second-gpu-options.md` |
| `symmetric-buffers-without-multicast` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/symmetric-buffers-without-multicast.md` |
| `symmetric-memory-epoch-flag-barriers` | `multi-gpu` | reference | none | medium | `techniques/multi-gpu/symmetric-memory-epoch-flag-barriers.md` |
| `tensor-parallel-expert-split-without-p2p` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/tensor-parallel-expert-split-without-p2p.md` |
| `tensor-parallel-tp2-over-pcie` | `multi-gpu` | candidate | P2 | high | `techniques/multi-gpu/tensor-parallel-tp2-over-pcie.md` |
| `three-stream-expert-prefill-exchange` | `multi-gpu` | not-applicable | none | high | `techniques/multi-gpu/three-stream-expert-prefill-exchange.md` |
| `vmm-symmetric-memory-not-legacy-ipc` | `multi-gpu` | reference | none | medium | `techniques/multi-gpu/vmm-symmetric-memory-not-legacy-ipc.md` |
| `vocab-sharded-sampling-across-gpus` | `multi-gpu` | candidate | P3 | high | `techniques/multi-gpu/vocab-sharded-sampling-across-gpus.md` |
| `avoid-slow-libm-and-fp64-in-hot-kernels` | `numerics` | candidate | P2 | medium | `techniques/numerics/avoid-slow-libm-and-fp64-in-hot-kernels.md` |
| `batch-invariant-gemm-numerics` | `numerics` | reference | none | high | `techniques/numerics/batch-invariant-gemm-numerics.md` |
| `coarse-block-int8-activation-quant` | `numerics` | candidate | P3 | low | `techniques/numerics/coarse-block-int8-activation-quant.md` |
| `deterministic-fixed-order-reductions` | `numerics` | implemented | none | high | `techniques/numerics/deterministic-fixed-order-reductions.md` |
| `emulate-reference-precision-without-native-format` | `numerics` | candidate | P3 | medium | `techniques/numerics/emulate-reference-precision-without-native-format.md` |
| `expert-nr-sweep-gfx906` | `numerics` | implemented | none | medium | `techniques/numerics/expert-nr-sweep-gfx906.md` |
| `explicit-fma-chains-rounding-match` | `numerics` | implemented | none | high | `techniques/numerics/explicit-fma-chains-rounding-match.md` |
| `fast-math-intrinsics-activations` | `numerics` | candidate | P3 | medium | `techniques/numerics/fast-math-intrinsics-activations.md` |
| `fast-rope-sincos-range-reduction` | `numerics` | candidate | P3 | medium | `techniques/numerics/fast-rope-sincos-range-reduction.md` |
| `fold-softmax-scale-log2e-into-scores` | `numerics` | rejected | none | high | `techniques/numerics/fold-softmax-scale-log2e-into-scores.md` |
| `fp32-precision-sensitive-intermediates` | `numerics` | implemented | none | high | `techniques/numerics/fp32-precision-sensitive-intermediates.md` |
| `fp8-ocp-e4m3-vs-fnuz-on-amd` | `numerics` | not-applicable | none | high | `techniques/numerics/fp8-ocp-e4m3-vs-fnuz-on-amd.md` |
| `fp8-softmax-probabilities-for-pv-mma` | `numerics` | not-applicable | none | high | `techniques/numerics/fp8-softmax-probabilities-for-pv-mma.md` |
| `lazy-online-softmax-rescaling` | `numerics` | candidate | P3 | low | `techniques/numerics/lazy-online-softmax-rescaling.md` |
| `match-reference-rounding-points` | `numerics` | reference | none | medium | `techniques/numerics/match-reference-rounding-points.md` |
| `mufu-exp-offload-polynomial-lut` | `numerics` | reference | none | medium | `techniques/numerics/mufu-exp-offload-polynomial-lut.md` |
| `packed-f16x2-softmax-exponentials` | `numerics` | reference | none | medium | `techniques/numerics/packed-f16x2-softmax-exponentials.md` |
| `periodic-fp32-fold-low-precision-accumulator` | `numerics` | not-applicable | none | high | `techniques/numerics/periodic-fp32-fold-low-precision-accumulator.md` |
| `reduced-precision-partials-and-attention-accumulation` | `numerics` | reference | none | medium | `techniques/numerics/reduced-precision-partials-and-attention-accumulation.md` |
| `skip-scale-before-rmsnorm` | `numerics` | not-applicable | none | medium | `techniques/numerics/skip-scale-before-rmsnorm.md` |
| `softmax-denominator-accumulation` | `numerics` | not-applicable | none | high | `techniques/numerics/softmax-denominator-accumulation.md` |
| `tf32-error-bound-rescore-topk` | `numerics` | rejected | none | medium | `techniques/numerics/tf32-error-bound-rescore-topk.md` |
| `background-page-cache-prewarm-mmapped-tables` | `offload-memory` | candidate | P2 | high | `techniques/offload-memory/background-page-cache-prewarm-mmapped-tables.md` |
| `batched-expert-dma-cudamemcpybatchasync` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/batched-expert-dma-cudamemcpybatchasync.md` |
| `dram-contention-ceiling-host-expert-streaming` | `offload-memory` | reference | none | high | `techniques/offload-memory/dram-contention-ceiling-host-expert-streaming.md` |
| `dual-size-traffic-proportioned-moe-arena` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/dual-size-traffic-proportioned-moe-arena.md` |
| `elastic-kv-shared-with-expert-cache` | `offload-memory` | implemented | none | medium | `techniques/offload-memory/elastic-kv-shared-with-expert-cache.md` |
| `engram-table-on-nvme` | `offload-memory` | implemented | none | high | `techniques/offload-memory/engram-table-on-nvme.md` |
| `evict-model-file-page-cache-before-arena` | `offload-memory` | implemented | none | high | `techniques/offload-memory/evict-model-file-page-cache-before-arena.md` |
| `free-dead-weight-copies-to-grow-kv-pool` | `offload-memory` | implemented | none | medium | `techniques/offload-memory/free-dead-weight-copies-to-grow-kv-pool.md` |
| `host-lane-queue-discipline-gfx906` | `offload-memory` | reference | none | medium | `techniques/offload-memory/host-lane-queue-discipline-gfx906.md` |
| `hugepage-pinned-host-arena` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/hugepage-pinned-host-arena.md` |
| `kv-streaming-resident-window` | `offload-memory` | reference | none | medium | `techniques/offload-memory/kv-streaming-resident-window.md` |
| `llama-cpp-tensor-override-expert-offload` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/llama-cpp-tensor-override-expert-offload.md` |
| `low-ram-expert-modes-resident-complement` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/low-ram-expert-modes-resident-complement.md` |
| `metal-mtlio-nvme-moe-expert-streaming` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/metal-mtlio-nvme-moe-expert-streaming.md` |
| `mincore-residency-adaptive-stager-threads` | `offload-memory` | reference | none | medium | `techniques/offload-memory/mincore-residency-adaptive-stager-threads.md` |
| `ngram-table-paged-from-ssd` | `offload-memory` | implemented | none | high | `techniques/offload-memory/ngram-table-paged-from-ssd.md` |
| `nvme-expert-tier-batched-reads-prefetch` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/nvme-expert-tier-batched-reads-prefetch.md` |
| `pcie-streaming-of-missed-experts-to-gpu` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/pcie-streaming-of-missed-experts-to-gpu.md` |
| `phase-aliased-vram-lending` | `offload-memory` | candidate | P3 | medium | `techniques/offload-memory/phase-aliased-vram-lending.md` |
| `pinned-staging-for-per-token-h2d-inputs` | `offload-memory` | candidate | P3 | medium | `techniques/offload-memory/pinned-staging-for-per-token-h2d-inputs.md` |
| `prefill-expert-streaming-across-multiple-host-links` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/prefill-expert-streaming-across-multiple-host-links.md` |
| `ram-tier-fetch-cost-gfx906` | `offload-memory` | reference | none | medium | `techniques/offload-memory/ram-tier-fetch-cost-gfx906.md` |
| `stream-ordered-pinned-ring-uploads` | `offload-memory` | implemented | none | medium | `techniques/offload-memory/stream-ordered-pinned-ring-uploads.md` |
| `stream-ordered-pool-for-transient-buffers` | `offload-memory` | implemented | none | medium | `techniques/offload-memory/stream-ordered-pool-for-transient-buffers.md` |
| `tiered-expert-placement-vram-ram-nvme` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/tiered-expert-placement-vram-ram-nvme.md` |
| `token-embedding-in-host-ram-uva` | `offload-memory` | implemented | none | high | `techniques/offload-memory/token-embedding-in-host-ram-uva.md` |
| `unified-memory-oversubscription` | `offload-memory` | not-applicable | none | high | `techniques/offload-memory/unified-memory-oversubscription.md` |
| `vision-tower-host-streaming` | `offload-memory` | candidate | P2 | high | `techniques/offload-memory/vision-tower-host-streaming.md` |
| `vision-tower-in-host-ram-or-cpu` | `offload-memory` | candidate | P3 | medium | `techniques/offload-memory/vision-tower-in-host-ram-or-cpu.md` |
| `vram-budget-planning-and-fit-checks` | `offload-memory` | reference | none | high | `techniques/offload-memory/vram-budget-planning-and-fit-checks.md` |
| `async-overlap-scheduler-unneeded` | `prefill-batching` | reference | none | high | `techniques/prefill-batching/async-overlap-scheduler-unneeded.md` |
| `bitwise-exact-batched-rows-metal-moe-decode` | `prefill-batching` | implemented | none | medium | `techniques/prefill-batching/bitwise-exact-batched-rows-metal-moe-decode.md` |
| `conservative-kv-admission-no-preemption` | `prefill-batching` | implemented | none | medium | `techniques/prefill-batching/conservative-kv-admission-no-preemption.md` |
| `fixed-batch-window-bounded-queue` | `prefill-batching` | implemented | none | high | `techniques/prefill-batching/fixed-batch-window-bounded-queue.md` |
| `flat-token-budget-continuous-batching` | `prefill-batching` | candidate | P2 | medium | `techniques/prefill-batching/flat-token-budget-continuous-batching.md` |
| `large-prefill-chunk-size` | `prefill-batching` | implemented | none | high | `techniques/prefill-batching/large-prefill-chunk-size.md` |
| `layer-major-whole-prompt-moe-prefill` | `prefill-batching` | implemented | none | medium | `techniques/prefill-batching/layer-major-whole-prompt-moe-prefill.md` |
| `merged-decode-left-padded-kv` | `prefill-batching` | implemented | none | high | `techniques/prefill-batching/merged-decode-left-padded-kv.md` |
| `prefill-aliased-scratch-arena` | `prefill-batching` | implemented | none | high | `techniques/prefill-batching/prefill-aliased-scratch-arena.md` |
| `prefill-cadence-vs-decode-latency` | `prefill-batching` | implemented | none | high | `techniques/prefill-batching/prefill-cadence-vs-decode-latency.md` |
| `prefill-consumed-rows-only-output` | `prefill-batching` | implemented | none | medium | `techniques/prefill-batching/prefill-consumed-rows-only-output.md` |
| `prefill-cpu-share-few-token-experts` | `prefill-batching` | not-applicable | none | high | `techniques/prefill-batching/prefill-cpu-share-few-token-experts.md` |
| `prefill-delayer-coalesce-later-turns` | `prefill-batching` | rejected | none | high | `techniques/prefill-batching/prefill-delayer-coalesce-later-turns.md` |
| `prefill-dense-sub-batch-matches-chunk` | `prefill-batching` | implemented | none | medium | `techniques/prefill-batching/prefill-dense-sub-batch-matches-chunk.md` |
| `prefill-dependency-cone-late-layers` | `prefill-batching` | not-applicable | none | medium | `techniques/prefill-batching/prefill-dependency-cone-late-layers.md` |
| `prefill-expert-streaming-staging-buffers` | `prefill-batching` | not-applicable | none | high | `techniques/prefill-batching/prefill-expert-streaming-staging-buffers.md` |
| `prefill-minimum-chunk-count-floor` | `prefill-batching` | not-applicable | none | medium | `techniques/prefill-batching/prefill-minimum-chunk-count-floor.md` |
| `prefill-prompt-gemm-path-f16-table` | `prefill-batching` | not-applicable | none | high | `techniques/prefill-batching/prefill-prompt-gemm-path-f16-table.md` |
| `prefill-tail-balanced-chunk-split` | `prefill-batching` | candidate | P3 | medium | `techniques/prefill-batching/prefill-tail-balanced-chunk-split.md` |
| `shared-prefix-dedup-in-prefill-cohort` | `prefill-batching` | candidate | P2 | medium | `techniques/prefill-batching/shared-prefix-dedup-in-prefill-cohort.md` |
| `slot-slab-batched-decode` | `prefill-batching` | implemented | none | medium | `techniques/prefill-batching/slot-slab-batched-decode.md` |
| `spatial-prefill-decode-multiplexing` | `prefill-batching` | not-applicable | none | high | `techniques/prefill-batching/spatial-prefill-decode-multiplexing.md` |
| `two-stream-prefill-microbatch-overlap` | `prefill-batching` | rejected | none | high | `techniques/prefill-batching/two-stream-prefill-microbatch-overlap.md` |
| `unread-last-layer-skip-breakable-cuda-graph` | `prefill-batching` | candidate | P2 | medium | `techniques/prefill-batching/unread-last-layer-skip-breakable-cuda-graph.md` |
| `wide-chunk-expert-grouped-nvme-moe-prefill` | `prefill-batching` | not-applicable | none | high | `techniques/prefill-batching/wide-chunk-expert-grouped-nvme-moe-prefill.md` |
| `agent-session-calibration-corpus` | `quant-calibration` | reference | none | medium | `techniques/quant-calibration/agent-session-calibration-corpus.md` |
| `batched-cuda-gptq-many-experts` | `quant-calibration` | not-applicable | none | high | `techniques/quant-calibration/batched-cuda-gptq-many-experts.md` |
| `calibration-with-model-own-reasoning-traces` | `quant-calibration` | reference | none | medium | `techniques/quant-calibration/calibration-with-model-own-reasoning-traces.md` |
| `cross-layer-expert-tier-allocation-error-per-byte` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md` |
| `depth-and-down-proj-weighted-expert-bit-layout` | `quant-calibration` | implemented | none | high | `techniques/quant-calibration/depth-and-down-proj-weighted-expert-bit-layout.md` |
| `disjoint-calibration-heldout-corpora` | `quant-calibration` | reference | none | medium | `techniques/quant-calibration/disjoint-calibration-heldout-corpora.md` |
| `fast-fractional-k-trellis-viterbi-kernel` | `quant-calibration` | not-applicable | none | high | `techniques/quant-calibration/fast-fractional-k-trellis-viterbi-kernel.md` |
| `gptq-error-feedback-on-iq-codebooks` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/gptq-error-feedback-on-iq-codebooks.md` |
| `hadamard-rotation-defeats-importance-weighting` | `quant-calibration` | reference | none | medium | `techniques/quant-calibration/hadamard-rotation-defeats-importance-weighting.md` |
| `held-out-calibration-transfer-diagnostics` | `quant-calibration` | reference | none | medium | `techniques/quant-calibration/held-out-calibration-transfer-diagnostics.md` |
| `hessian-damping-ldlq-calibration-transfer` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/hessian-damping-ldlq-calibration-transfer.md` |
| `hessian-weighted-group-scale-refit` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/hessian-weighted-group-scale-refit.md` |
| `hybrid-gguf-mixed-tensor-recipes` | `quant-calibration` | implemented | none | high | `techniques/quant-calibration/hybrid-gguf-mixed-tensor-recipes.md` |
| `layer-streamed-calibration-forward` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/layer-streamed-calibration-forward.md` |
| `loop-aware-joint-hessian-calibration` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/loop-aware-joint-hessian-calibration.md` |
| `low-vram-bf16-accumulator-calibration-and-rel-rmse-gate` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/low-vram-bf16-accumulator-calibration-and-rel-rmse-gate.md` |
| `mse-shrinkage-output-gain-correction` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/mse-shrinkage-output-gain-correction.md` |
| `mtp-layer-identity-hessian-quant` | `quant-calibration` | reference | none | medium | `techniques/quant-calibration/mtp-layer-identity-hessian-quant.md` |
| `multi-pod-layer-block-quantization` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/multi-pod-layer-block-quantization.md` |
| `multi-precision-expert-pool-manifest` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/multi-precision-expert-pool-manifest.md` |
| `noise-injection-kl-sensitivity-bit-allocation` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/noise-injection-kl-sensitivity-bit-allocation.md` |
| `per-expert-gptq-routing-weighted-down-hessian` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/per-expert-gptq-routing-weighted-down-hessian.md` |
| `per-expert-hessian-shrinkage-to-layer-hessian` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/per-expert-hessian-shrinkage-to-layer-hessian.md` |
| `per-expert-hessians-from-stored-activations` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/per-expert-hessians-from-stored-activations.md` |
| `rare-expert-calibration-coverage-topup` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/rare-expert-calibration-coverage-topup.md` |
| `rco-riemannian-bit-allocation-teacher-kl` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/rco-riemannian-bit-allocation-teacher-kl.md` |
| `requant-from-published-lowbit-double-rounding` | `quant-calibration` | reference | none | high | `techniques/quant-calibration/requant-from-published-lowbit-double-rounding.md` |
| `resumable-layer-cache-quant-pipeline` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/resumable-layer-cache-quant-pipeline.md` |
| `runtime-cost-aware-bit-allocation` | `quant-calibration` | not-applicable | none | low | `techniques/quant-calibration/runtime-cost-aware-bit-allocation.md` |
| `sensitivity-tiered-mixed-precision-plan` | `quant-calibration` | implemented | none | high | `techniques/quant-calibration/sensitivity-tiered-mixed-precision-plan.md` |
| `sequential-quantized-input-calibration` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/sequential-quantized-input-calibration.md` |
| `single-gpu-quantizer-worker-pool` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/single-gpu-quantizer-worker-pool.md` |
| `yaqa-kronecker-kl-hessians` | `quant-calibration` | not-applicable | none | medium | `techniques/quant-calibration/yaqa-kronecker-kl-hessians.md` |
| `byte-permute-register-lut-decode` | `quant-weights` | implemented | none | high | `techniques/quant-weights/byte-permute-register-lut-decode.md` |
| `codebook-screening-gaussian-rd-bound` | `quant-weights` | reference | none | high | `techniques/quant-weights/codebook-screening-gaussian-rd-bound.md` |
| `deepgemm-w4a8-decode-tricks` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/deepgemm-w4a8-decode-tricks.md` |
| `dense-4bit-fp16-scale-per-16` | `quant-weights` | candidate | P3 | low | `techniques/quant-weights/dense-4bit-fp16-scale-per-16.md` |
| `dense-projection-sub-q8-quant` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/dense-projection-sub-q8-quant.md` |
| `ds4-reader-type-gate` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/ds4-reader-type-gate.md` |
| `e2m1-to-e4m3-exact-upconvert` | `quant-weights` | implemented | none | high | `techniques/quant-weights/e2m1-to-e4m3-exact-upconvert.md` |
| `entropy-coded-lossless-weights` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/entropy-coded-lossless-weights.md` |
| `exl2-hybrid-cpu-moe` | `quant-weights` | not-applicable | none | high | `techniques/quant-weights/exl2-hybrid-cpu-moe.md` |
| `exl3-qtip-trellis-quant` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/exl3-qtip-trellis-quant.md` |
| `fp4-bf16-converter-census` | `quant-weights` | reference | none | high | `techniques/quant-weights/fp4-bf16-converter-census.md` |
| `fp4-scale-reencode-exponent-fold` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/fp4-scale-reencode-exponent-fold.md` |
| `fp8-block-scaled-cublaslt` | `quant-weights` | not-applicable | none | high | `techniques/quant-weights/fp8-block-scaled-cublaslt.md` |
| `fp8-block-scaled-projection-exact-order-gemv` | `quant-weights` | candidate | P3 | low | `techniques/quant-weights/fp8-block-scaled-projection-exact-order-gemv.md` |
| `fp8-weight-only-pow2-row-scales-amd` | `quant-weights` | candidate | P2 | medium | `techniques/quant-weights/fp8-weight-only-pow2-row-scales-amd.md` |
| `funnelshift-trellis-state-extract` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/funnelshift-trellis-state-extract.md` |
| `gfx906-quant-decode-instruction-budget` | `quant-weights` | not-applicable | none | high | `techniques/quant-weights/gfx906-quant-decode-instruction-budget.md` |
| `ggml-iq-codebook-expert-kernels` | `quant-weights` | candidate | P3 | medium | `techniques/quant-weights/ggml-iq-codebook-expert-kernels.md` |
| `gptq-hadamard-int4-g128-experts` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/gptq-hadamard-int4-g128-experts.md` |
| `gsq-rco-scalar-grid-quants` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/gsq-rco-scalar-grid-quants.md` |
| `gyro-hadamard-trellis-gguf-experts` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/gyro-hadamard-trellis-gguf-experts.md` |
| `hadamard-128-expert-rotation` | `quant-weights` | candidate | P3 | medium | `techniques/quant-weights/hadamard-128-expert-rotation.md` |
| `hotness-split-native-mxfp4-cold-requant` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/hotness-split-native-mxfp4-cold-requant.md` |
| `hyper-connection-q8-weight-only` | `quant-weights` | implemented | none | high | `techniques/quant-weights/hyper-connection-q8-weight-only.md` |
| `ik-llama-kt-trellis-types` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/ik-llama-kt-trellis-types.md` |
| `integer-k-trellis-branchless-decode` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/integer-k-trellis-branchless-decode.md` |
| `iq2xxs-fourth-expert-tier` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/iq2xxs-fourth-expert-tier.md` |
| `k-permuted-nvfp4-scale-layout-wgmma` | `quant-weights` | not-applicable | none | high | `techniques/quant-weights/k-permuted-nvfp4-scale-layout-wgmma.md` |
| `lloyd-fitted-scalar-codebook-experts` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/lloyd-fitted-scalar-codebook-experts.md` |
| `lm-head-embedding-requant` | `quant-weights` | implemented | none | high | `techniques/quant-weights/lm-head-embedding-requant.md` |
| `lossless-12bit-bf16-weight-codec` | `quant-weights` | candidate | P2 | medium | `techniques/quant-weights/lossless-12bit-bf16-weight-codec.md` |
| `lossless-6bit-nvfp4-block-scales` | `quant-weights` | candidate | P3 | low | `techniques/quant-weights/lossless-6bit-nvfp4-block-scales.md` |
| `low-bit-format-survey-batch1-gemv` | `quant-weights` | reference | none | high | `techniques/quant-weights/low-bit-format-survey-batch1-gemv.md` |
| `magic-number-byte-perm-dequant` | `quant-weights` | implemented | none | high | `techniques/quant-weights/magic-number-byte-perm-dequant.md` |
| `native-fp4-block-scaled-mma` | `quant-weights` | not-applicable | none | high | `techniques/quant-weights/native-fp4-block-scaled-mma.md` |
| `nvfp4-e2m1-bf16-shift-mask-decode` | `quant-weights` | implemented | none | high | `techniques/quant-weights/nvfp4-e2m1-bf16-shift-mask-decode.md` |
| `nvfp4-entropy-no-repack-lever` | `quant-weights` | reference | none | high | `techniques/quant-weights/nvfp4-entropy-no-repack-lever.md` |
| `nvfp4-expert-scale-handling` | `quant-weights` | implemented | none | high | `techniques/quant-weights/nvfp4-expert-scale-handling.md` |
| `nvfp4-routed-experts-hybrid-engine` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/nvfp4-routed-experts-hybrid-engine.md` |
| `on-gpu-codebook-requant-at-load-scale-search` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/on-gpu-codebook-requant-at-load-scale-search.md` |
| `on-gpu-hadamard-lloyd-max-load-quant` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/on-gpu-hadamard-lloyd-max-load-quant.md` |
| `packed-int8-sign-flip-xor-add` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/packed-int8-sign-flip-xor-add.md` |
| `patch-exllamav3-quantizer-new-trellis` | `quant-weights` | reference | none | medium | `techniques/quant-weights/patch-exllamav3-quantizer-new-trellis.md` |
| `per-expert-scalar-quant-tiers` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/per-expert-scalar-quant-tiers.md` |
| `qad-fractional-q4-g256-w4a8-unpack` | `quant-weights` | candidate | P3 | low | `techniques/quant-weights/qad-fractional-q4-g256-w4a8-unpack.md` |
| `quantized-draft-model` | `quant-weights` | implemented | none | high | `techniques/quant-weights/quantized-draft-model.md` |
| `reference-ptx-table-extraction` | `quant-weights` | reference | none | high | `techniques/quant-weights/reference-ptx-table-extraction.md` |
| `selective-bf16-shadow-copies` | `quant-weights` | candidate | P3 | low | `techniques/quant-weights/selective-bf16-shadow-copies.md` |
| `single-cacheline-half2-pair-lut-metal` | `quant-weights` | not-applicable | none | high | `techniques/quant-weights/single-cacheline-half2-pair-lut-metal.md` |
| `sm52-in-place-per-row-planar-q6k-q8-0` | `quant-weights` | implemented | none | high | `techniques/quant-weights/sm52-in-place-per-row-planar-q6k-q8-0.md` |
| `smem-lut-fp4-decode` | `quant-weights` | not-applicable | none | medium | `techniques/quant-weights/smem-lut-fp4-decode.md` |
| `store-weights-in-narrowest-exact-format` | `quant-weights` | implemented | none | high | `techniques/quant-weights/store-weights-in-narrowest-exact-format.md` |
| `t16-trellis-codebook` | `quant-weights` | implemented | none | high | `techniques/quant-weights/t16-trellis-codebook.md` |
| `tiled-gguf-mma-layout` | `quant-weights` | implemented | none | high | `techniques/quant-weights/tiled-gguf-mma-layout.md` |
| `trellis-tile-position-order-for-gemv` | `quant-weights` | implemented | none | high | `techniques/quant-weights/trellis-tile-position-order-for-gemv.md` |
| `two-bit-hadamard-scalar-ls-refit` | `quant-weights` | not-applicable | none | high | `techniques/quant-weights/two-bit-hadamard-scalar-ls-refit.md` |
| `deterministic-multiblock-argmax-lowest-index` | `sampling` | implemented | none | high | `techniques/sampling/deterministic-multiblock-argmax-lowest-index.md` |
| `exact-speculative-rejection-sampling` | `sampling` | implemented | none | high | `techniques/sampling/exact-speculative-rejection-sampling.md` |
| `gpu-sampling-ids-only-readback` | `sampling` | implemented | none | high | `techniques/sampling/gpu-sampling-ids-only-readback.md` |
| `gumbel-max-counter-hash-sampling` | `sampling` | not-applicable | none | medium | `techniques/sampling/gumbel-max-counter-hash-sampling.md` |
| `hashed-gumbel-noise-exact-verify` | `sampling` | implemented | none | high | `techniques/sampling/hashed-gumbel-noise-exact-verify.md` |
| `hesitation-token-logit-penalty` | `sampling` | not-applicable | none | medium | `techniques/sampling/hesitation-token-logit-penalty.md` |
| `host-sampler-candidate-truncation` | `sampling` | candidate | P3 | low | `techniques/sampling/host-sampler-candidate-truncation.md` |
| `radix-select-topk-topp-threshold` | `sampling` | candidate | P2 | medium | `techniques/sampling/radix-select-topk-topp-threshold.md` |
| `sampling-defaults-against-quant-overthinking` | `sampling` | reference | none | medium | `techniques/sampling/sampling-defaults-against-quant-overthinking.md` |
| `screened-lm-head-exact-argmax` | `sampling` | implemented | none | high | `techniques/sampling/screened-lm-head-exact-argmax.md` |
| `sort-free-small-k-topk-multiblock-softmax` | `sampling` | candidate | P3 | medium | `techniques/sampling/sort-free-small-k-topk-multiblock-softmax.md` |
| `sparse-penalties-logit-bias-single-pass` | `sampling` | candidate | P2 | medium | `techniques/sampling/sparse-penalties-logit-bias-single-pass.md` |
| `structured-output-grammar-masks-llguidance` | `sampling` | candidate | P2 | medium | `techniques/sampling/structured-output-grammar-masks-llguidance.md` |
| `temperature-matched-stochastic-drafting` | `sampling` | implemented | none | high | `techniques/sampling/temperature-matched-stochastic-drafting.md` |
| `two-bit-q2-lm-head-screen-rescore` | `sampling` | not-applicable | none | medium | `techniques/sampling/two-bit-q2-lm-head-screen-rescore.md` |
| `agent-harness-cacheable-history` | `serving-system` | reference | none | high | `techniques/serving-system/agent-harness-cacheable-history.md` |
| `agent-tool-loop-repetition-mitigations` | `serving-system` | not-applicable | none | high | `techniques/serving-system/agent-tool-loop-repetition-mitigations.md` |
| `announced-load-prewarm` | `serving-system` | not-applicable | none | high | `techniques/serving-system/announced-load-prewarm.md` |
| `batched-unmerged-multi-lora` | `serving-system` | not-applicable | none | high | `techniques/serving-system/batched-unmerged-multi-lora.md` |
| `bounded-per-model-stream-pool` | `serving-system` | not-applicable | none | medium | `techniques/serving-system/bounded-per-model-stream-pool.md` |
| `bounded-staging-weight-loader-low-ram` | `serving-system` | candidate | P3 | medium | `techniques/serving-system/bounded-staging-weight-loader-low-ram.md` |
| `cache-postprocessed-weights-across-loads` | `serving-system` | implemented | none | medium | `techniques/serving-system/cache-postprocessed-weights-across-loads.md` |
| `cancel-slow-starting-hosts` | `serving-system` | not-applicable | none | high | `techniques/serving-system/cancel-slow-starting-hosts.md` |
| `chat-prompt-token-cache` | `serving-system` | candidate | P3 | medium | `techniques/serving-system/chat-prompt-token-cache.md` |
| `cross-provider-bridge-serving` | `serving-system` | not-applicable | none | high | `techniques/serving-system/cross-provider-bridge-serving.md` |
| `cuda-context-thread-affinity` | `serving-system` | implemented | none | high | `techniques/serving-system/cuda-context-thread-affinity.md` |
| `dense-weight-edit-overlay-gguf` | `serving-system` | candidate | P3 | medium | `techniques/serving-system/dense-weight-edit-overlay-gguf.md` |
| `direct-io-parallel-pread-pinned-staging-loader` | `serving-system` | candidate | P3 | medium | `techniques/serving-system/direct-io-parallel-pread-pinned-staging-loader.md` |
| `drain-forecast-elastic-scaling` | `serving-system` | not-applicable | none | high | `techniques/serving-system/drain-forecast-elastic-scaling.md` |
| `duplex-voice-jitter-cushion` | `serving-system` | not-applicable | none | high | `techniques/serving-system/duplex-voice-jitter-cushion.md` |
| `engine-thread-clean-shutdown` | `serving-system` | implemented | none | high | `techniques/serving-system/engine-thread-clean-shutdown.md` |
| `exact-driver-bake-parity-gate` | `serving-system` | not-applicable | none | high | `techniques/serving-system/exact-driver-bake-parity-gate.md` |
| `fast-load-time-weight-repack` | `serving-system` | candidate | P2 | medium | `techniques/serving-system/fast-load-time-weight-repack.md` |
| `fast-readiness-signaling` | `serving-system` | candidate | P2 | medium | `techniques/serving-system/fast-readiness-signaling.md` |
| `fastsafetensors-gated-by-memory-headroom` | `serving-system` | not-applicable | none | high | `techniques/serving-system/fastsafetensors-gated-by-memory-headroom.md` |
| `first-token-budget-cold-and-warm-start` | `serving-system` | reference | none | medium | `techniques/serving-system/first-token-budget-cold-and-warm-start.md` |
| `fixed-kv-byte-budget-skip-profiling` | `serving-system` | implemented | none | high | `techniques/serving-system/fixed-kv-byte-budget-skip-profiling.md` |
| `fleet-simulator-replay-calibration` | `serving-system` | not-applicable | none | high | `techniques/serving-system/fleet-simulator-replay-calibration.md` |
| `gguf-container-custom-types-single-file` | `serving-system` | implemented | none | medium | `techniques/serving-system/gguf-container-custom-types-single-file.md` |
| `gguf-native-block-decoders` | `serving-system` | implemented | none | high | `techniques/serving-system/gguf-native-block-decoders.md` |
| `gpu-hour-vs-per-token-break-even` | `serving-system` | not-applicable | none | high | `techniques/serving-system/gpu-hour-vs-per-token-break-even.md` |
| `gpu-memory-snapshot-restore` | `serving-system` | not-applicable | none | high | `techniques/serving-system/gpu-memory-snapshot-restore.md` |
| `header-only-manifest-byte-range` | `serving-system` | not-applicable | none | medium | `techniques/serving-system/header-only-manifest-byte-range.md` |
| `hydration-dirty-page-writeback-throttling` | `serving-system` | not-applicable | none | high | `techniques/serving-system/hydration-dirty-page-writeback-throttling.md` |
| `idle-tail-from-request-spacing` | `serving-system` | not-applicable | none | high | `techniques/serving-system/idle-tail-from-request-spacing.md` |
| `incremental-tool-call-streaming` | `serving-system` | implemented | none | high | `techniques/serving-system/incremental-tool-call-streaming.md` |
| `inline-cuda-build-in-prepare` | `serving-system` | not-applicable | none | high | `techniques/serving-system/inline-cuda-build-in-prepare.md` |
| `kv-state-forking-parallel-lanes` | `serving-system` | candidate | P3 | low | `techniques/serving-system/kv-state-forking-parallel-lanes.md` |
| `lazy-prompt-decode` | `serving-system` | implemented | none | medium | `techniques/serving-system/lazy-prompt-decode.md` |
| `least-loaded-pool-routing-adapter-affinity` | `serving-system` | not-applicable | none | high | `techniques/serving-system/least-loaded-pool-routing-adapter-affinity.md` |
| `llama-cpp-router-multi-model` | `serving-system` | not-applicable | none | high | `techniques/serving-system/llama-cpp-router-multi-model.md` |
| `measured-network-cpu-aware-placement` | `serving-system` | not-applicable | none | high | `techniques/serving-system/measured-network-cpu-aware-placement.md` |
| `metal-residency-set-keepalive-and-staging-quant` | `serving-system` | not-applicable | none | high | `techniques/serving-system/metal-residency-set-keepalive-and-staging-quant.md` |
| `native-single-binary-engine` | `serving-system` | not-applicable | none | high | `techniques/serving-system/native-single-binary-engine.md` |
| `non-blocking-fleet-control-loop` | `serving-system` | not-applicable | none | high | `techniques/serving-system/non-blocking-fleet-control-loop.md` |
| `object-store-shard-splitting` | `serving-system` | not-applicable | none | high | `techniques/serving-system/object-store-shard-splitting.md` |
| `odirect-disk-overflow-hydration-buffer` | `serving-system` | not-applicable | none | high | `techniques/serving-system/odirect-disk-overflow-hydration-buffer.md` |
| `on-demand-adapter-loading` | `serving-system` | not-applicable | none | high | `techniques/serving-system/on-demand-adapter-loading.md` |
| `overlap-engine-start-with-download` | `serving-system` | not-applicable | none | high | `techniques/serving-system/overlap-engine-start-with-download.md` |
| `overlapped-download-h2d-weight-streaming` | `serving-system` | not-applicable | none | high | `techniques/serving-system/overlapped-download-h2d-weight-streaming.md` |
| `parallel-hedged-range-download-hydration` | `serving-system` | not-applicable | none | high | `techniques/serving-system/parallel-hedged-range-download-hydration.md` |
| `per-model-engine-builds` | `serving-system` | not-applicable | none | high | `techniques/serving-system/per-model-engine-builds.md` |
| `prebaked-compile-cache-per-gpu` | `serving-system` | implemented | none | high | `techniques/serving-system/prebaked-compile-cache-per-gpu.md` |
| `prefix-affinity-replica-routing` | `serving-system` | not-applicable | none | high | `techniques/serving-system/prefix-affinity-replica-routing.md` |
| `preimported-forkserver-engine-core` | `serving-system` | not-applicable | none | high | `techniques/serving-system/preimported-forkserver-engine-core.md` |
| `prequantized-fp8-w4a16-marlin-serving` | `serving-system` | implemented | none | medium | `techniques/serving-system/prequantized-fp8-w4a16-marlin-serving.md` |
| `process-checkpoint-restore-startup` | `serving-system` | not-applicable | none | high | `techniques/serving-system/process-checkpoint-restore-startup.md` |
| `prune-foreign-arch-cubins` | `serving-system` | not-applicable | none | high | `techniques/serving-system/prune-foreign-arch-cubins.md` |
| `q4x-aligned-json-header-container` | `serving-system` | not-applicable | none | medium | `techniques/serving-system/q4x-aligned-json-header-container.md` |
| `reasoning-effort-mapping-and-prompt-parity` | `serving-system` | implemented | none | high | `techniques/serving-system/reasoning-effort-mapping-and-prompt-parity.md` |
| `record-stream-host-lead-oom-thrashing` | `serving-system` | not-applicable | none | high | `techniques/serving-system/record-stream-host-lead-oom-thrashing.md` |
| `remove-scheduler-host-collectives` | `serving-system` | not-applicable | none | high | `techniques/serving-system/remove-scheduler-host-collectives.md` |
| `report-cached-prompt-tokens-in-usage` | `serving-system` | implemented | none | high | `techniques/serving-system/report-cached-prompt-tokens-in-usage.md` |
| `resident-weight-daemon-across-restarts` | `serving-system` | not-applicable | none | high | `techniques/serving-system/resident-weight-daemon-across-restarts.md` |
| `router-upstream-keepalive` | `serving-system` | not-applicable | none | high | `techniques/serving-system/router-upstream-keepalive.md` |
| `runtime-env-from-object-storage` | `serving-system` | not-applicable | none | high | `techniques/serving-system/runtime-env-from-object-storage.md` |
| `runtime-low-rank-model-overlays` | `serving-system` | not-applicable | none | high | `techniques/serving-system/runtime-low-rank-model-overlays.md` |
| `segment-aware-chat-template-tokenization` | `serving-system` | candidate | P1 | high | `techniques/serving-system/segment-aware-chat-template-tokenization.md` |
| `shared-gpu-host-multi-endpoint` | `serving-system` | not-applicable | none | high | `techniques/serving-system/shared-gpu-host-multi-endpoint.md` |
| `sidecar-gguf-and-fp4-to-mxfp4-repack` | `serving-system` | implemented | none | medium | `techniques/serving-system/sidecar-gguf-and-fp4-to-mxfp4-repack.md` |
| `tcp-nodelay-streaming` | `serving-system` | implemented | none | medium | `techniques/serving-system/tcp-nodelay-streaming.md` |
| `text-only-checkpoint-drop-vision` | `serving-system` | implemented | none | medium | `techniques/serving-system/text-only-checkpoint-drop-vision.md` |
| `tokenizer-build-concurrent-with-load` | `serving-system` | candidate | P3 | medium | `techniques/serving-system/tokenizer-build-concurrent-with-load.md` |
| `tokenizer-parity-probe` | `serving-system` | implemented | none | medium | `techniques/serving-system/tokenizer-parity-probe.md` |
| `trim-python-imports-startup` | `serving-system` | reference | none | medium | `techniques/serving-system/trim-python-imports-startup.md` |
| `trim-vllm-startup-warmups` | `serving-system` | implemented | none | medium | `techniques/serving-system/trim-vllm-startup-warmups.md` |
| `triton-attention-on-sm120` | `serving-system` | implemented | none | medium | `techniques/serving-system/triton-attention-on-sm120.md` |
| `triton-mid-run-compile-census` | `serving-system` | reference | none | high | `techniques/serving-system/triton-mid-run-compile-census.md` |
| `webrtc-empty-ice-on-tailnet` | `serving-system` | not-applicable | none | high | `techniques/serving-system/webrtc-empty-ice-on-tailnet.md` |
| `dflash-block-diffusion-drafter` | `speculative` | implemented | none | high | `techniques/speculative/dflash-block-diffusion-drafter.md` |
| `dflash-candidate-selector-markov-walk` | `speculative` | implemented | none | high | `techniques/speculative/dflash-candidate-selector-markov-walk.md` |
| `dspark-builtin-block-draft-layers` | `speculative` | implemented | none | medium | `techniques/speculative/dspark-builtin-block-draft-layers.md` |
| `exact-spec-batch-invariant-verify` | `speculative` | implemented | none | high | `techniques/speculative/exact-spec-batch-invariant-verify.md` |
| `hybrid-lookup-plus-model-drafter` | `speculative` | implemented | none | high | `techniques/speculative/hybrid-lookup-plus-model-drafter.md` |
| `native-mtp-chained-self-speculation` | `speculative` | implemented | none | high | `techniques/speculative/native-mtp-chained-self-speculation.md` |
| `ple-conv-history-rewind-by-recompute` | `speculative` | implemented | none | high | `techniques/speculative/ple-conv-history-rewind-by-recompute.md` |
| `prompt-lookup-ngram-drafting` | `speculative` | implemented | none | high | `techniques/speculative/prompt-lookup-ngram-drafting.md` |
| `speculation-on-off-governor` | `speculative` | implemented | none | high | `techniques/speculative/speculation-on-off-governor.md` |
| `truncated-draft-vocabulary-head` | `speculative` | implemented | none | high | `techniques/speculative/truncated-draft-vocabulary-head.md` |
| `verify-on-multitoken-decode-kernels` | `speculative` | implemented | none | high | `techniques/speculative/verify-on-multitoken-decode-kernels.md` |
| `confidence-early-stop-drafting` | `speculative` | rejected | none | high | `techniques/speculative/confidence-early-stop-drafting.md` |
| `drafter-choice-and-draft-depth` | `speculative` | rejected | none | high | `techniques/speculative/drafter-choice-and-draft-depth.md` |
| `mtp-head-finetuning-and-adapter-alignment` | `speculative` | rejected | none | high | `techniques/speculative/mtp-head-finetuning-and-adapter-alignment.md` |
| `rejected-drafter-alternatives-survey` | `speculative` | rejected | none | medium | `techniques/speculative/rejected-drafter-alternatives-survey.md` |
| `speculative-riders-cold-chunk-lru-eviction-trap` | `speculative` | rejected | none | high | `techniques/speculative/speculative-riders-cold-chunk-lru-eviction-trap.md` |
| `verify-window-pipelined-rows-and-draft-policy` | `speculative` | not-applicable | none | high | `techniques/speculative/verify-window-pipelined-rows-and-draft-policy.md` |
| `cost-model-per-step-draft-length` | `speculative` | candidate | P2 | medium | `techniques/speculative/cost-model-per-step-draft-length.md` |
| `draft-kv-in-target-swa-slots` | `speculative` | candidate | P2 | high | `techniques/speculative/draft-kv-in-target-swa-slots.md` |
| `fused-sharded-draft-head-topk` | `speculative` | candidate | P2 | medium | `techniques/speculative/fused-sharded-draft-head-topk.md` |
| `greedy-accept-sync-elimination` | `speculative` | candidate | P2 | medium | `techniques/speculative/greedy-accept-sync-elimination.md` |
| `on-device-single-graph-spec-accept` | `speculative` | candidate | P2 | medium | `techniques/speculative/on-device-single-graph-spec-accept.md` |
| `suffix-automaton-shadow-view-drafting` | `speculative` | candidate | P2 | medium | `techniques/speculative/suffix-automaton-shadow-view-drafting.md` |
| `token-tree-verification` | `speculative` | candidate | P2 | medium | `techniques/speculative/token-tree-verification.md` |
| `verify-block-length-at-tile-stairs` | `speculative` | candidate | P2 | medium | `techniques/speculative/verify-block-length-at-tile-stairs.md` |
| `verify-rows-in-weight-bound-regime` | `speculative` | candidate | P2 | medium | `techniques/speculative/verify-rows-in-weight-bound-regime.md` |
| `burst-edit-predicted-outputs` | `speculative` | candidate | P3 | low | `techniques/speculative/burst-edit-predicted-outputs.md` |
| `constant-b-adaptive-two-branch-tree-recurrent-replay` | `speculative` | candidate | P3 | low | `techniques/speculative/constant-b-adaptive-two-branch-tree-recurrent-replay.md` |
| `cross-request-suffix-decoding` | `speculative` | candidate | P3 | low | `techniques/speculative/cross-request-suffix-decoding.md` |
| `cuda-graph-draft-loop` | `speculative` | candidate | P3 | medium | `techniques/speculative/cuda-graph-draft-loop.md` |
| `in-graph-verify-truncation-moe-masking` | `speculative` | candidate | P3 | low | `techniques/speculative/in-graph-verify-truncation-moe-masking.md` |
| `metal-single-cb-gpu-chained-mtp` | `speculative` | candidate | P3 | low | `techniques/speculative/metal-single-cb-gpu-chained-mtp.md` |
| `mixed-verify-prefill-step` | `speculative` | candidate | P3 | low | `techniques/speculative/mixed-verify-prefill-step.md` |
| `overlapped-side-stream-dflash-context-commit` | `speculative` | candidate | P3 | low | `techniques/speculative/overlapped-side-stream-dflash-context-commit.md` |
| `reanchor-drafts-from-rejected-rows` | `speculative` | candidate | P3 | low | `techniques/speculative/reanchor-drafts-from-rejected-rows.md` |
| `retrained-mtp-head-override` | `speculative` | candidate | P3 | low | `techniques/speculative/retrained-mtp-head-override.md` |
| `verify-window-by-batch-size` | `speculative` | candidate | P3 | medium | `techniques/speculative/verify-window-by-batch-size.md` |
| `vectorized-long-block-accept-kernel` | `speculative` | candidate | P3 | high | `techniques/speculative/vectorized-long-block-accept-kernel.md` |
| `wide-m32-cuda-graphed-suffix-burst-edit-ze` | `speculative` | candidate | P3 | low | `techniques/speculative/wide-m32-cuda-graphed-suffix-burst-edit-ze.md` |
| `zero-entropy-speculation-tree-verify` | `speculative` | candidate | P3 | medium | `techniques/speculative/zero-entropy-speculation-tree-verify.md` |
| `zero-extra-row-in-row-branch-verify` | `speculative` | candidate | P3 | low | `techniques/speculative/zero-extra-row-in-row-branch-verify.md` |
