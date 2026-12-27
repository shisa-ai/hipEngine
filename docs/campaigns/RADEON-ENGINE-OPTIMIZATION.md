---
status: current
owns: Source review of Caldera, Krater, Pyroclast and Carnelian and the experiments they motivate for Qwen4 on gfx1100 and NemoChonk on gfx1151.
---
# Radeon engine research and optimization campaign

**2026-12-27 · W7900 results.** Original NemoChonk reaches 123 tok/s with
multi-token prediction (MTP), up from 83 the day before and short of 140
tok/s. Keep the dense expert kernel. Qwen4's fastest tested hipEngine configuration used Q8 MTP, not
DFlash2. [Decisions and remaining blockers](#w7900-decisions) follow below.

The source review started with two questions:

1. **W7900, Qwen4:** how much time per committed token goes into the DFlash2
   sublayer boundary? Krater combines work that our native drafter still issues
   separately. Test that with our existing draft weights, not Krater's blend.
2. **Strix Halo, NemoChonk:** how many down-projection weight loads can we
   actually avoid after squared ReLU? Krater and Pyroclast both store the down
   matrix by column. Our small-batch path reuses weights across rows instead.
   The deciding measurement is the union of live columns across shared rows.

These are priorities for **measurement**, not a speed ranking. Reorder the
implementation queue by measured gap after the baseline. Do not start by
porting a Windows wait loop, an entire quant format, or a CPU offload runtime.
## W7900 decisions

These are experiment results on `epyc`, Radeon Pro W7900, HIP 7.15 and
AMD clang 23. The runs used `LLM.generate_detailed`, greedy sampling, an
8192-token context and no prefix reuse. For the batteries, each request
returned 129 tokens. The first belongs to prefill. Rates below invert the
median of three run means in milliseconds per subsequent committed token.

### Original NemoChonk Nano 95B A7B Preview

Before and after on 2026-12-27, over `mtpbench-code-general-ja` and
`gdn-prefill-category-heldouts` with one mode per process:

| | `ef80f7403f` | `d3ba1ed5b2` | v0.13.0 candidate |
| --- | ---: | ---: | ---: |
| MTP, two runs each | 12.074 / 12.068 ms/token | 8.398 / 8.523 ms/token | 8.113 / 8.109 ms/token |
| Plain decode, one run each | 14.652 ms/token | 10.383 ms/token | 9.981 ms/token |
| Median first token, MTP | 522 / 520 ms | 169 / 170 ms | 171 / 171 ms |

The last column is `8232f3f047` for MTP and `dd642f974d` for plain decode, on the
same NemoChonk code. All 18 prompts were faster at `d3ba1ed5b2` in both modes with
identical output; `e89fa40be6` changed the output since. Reaching 140
tok/s requires 7.143 ms/token. What changed, in order:

- [Free BF16 weights no route reads](../../benchmarks/experiments/2026-12-26-nemochonk-unread-bf16-ptFhnL9441Of.md) and map the embedding
  table, which leaves more VRAM for experts.
- [Share one slot pool](../../benchmarks/experiments/2026-12-26-nemochonk-shared-pool-14G2qXBnbbKQ.md) between all spilled banks. The
  measured plan spills 14 banks into 3672 slots.
- [Faster one-row trunk and 3-8 row expert kernels](../../benchmarks/experiments/2026-12-26-nemochonk-small-row-kernels-Pds2Qkne9Fme.md).
- [Run the routed experts beside the mixer](../../benchmarks/experiments/2026-12-26-nemochonk-routed-branch-stream-kGfGEgJDzlNd.md) on
  their own stream, after [copies alone](../../benchmarks/experiments/2026-12-26-nemochonk-copy-overlap-fxo3LFfO6zMp.md) proved the idea.
  A block's router reads the streams from before its mixer.

Settled since, so do not retry without new evidence:
[draft depth 2 or 3](../../benchmarks/experiments/2026-12-26-nemochonk-draft-depth-gNB5cii6UaPD.md) only ties depth 1, and
[running missed experts on the CPU](../../benchmarks/experiments/2026-12-26-nemochonk-cpu-experts-bBrEXjNM2wR0.md) was projected to gain
less than the second stream did. Filling the last 1.1 GiB of VRAM would save
about 0.2 ms per pass in route replay. What is left per two-row pass is mainly
trunk multiplies, copies in layers with several misses (replay: about 1.6 ms)
and gaps between about 700 launches. Outside the model, the engine loop leaves
the GPU idle for about 0.4 ms per cycle while it delivers tokens.
Most of the growing part was re-decoding the whole answer for every token, now
fixed for NemoChonk, Qwen4 and Gemma 4. A 6,000-token NemoChonk MTP answer went
from 9.28 to 8.80 ms/token, a 3,000-token plain Qwen4 answer from 16.07 to
14.05. About 0.25-0.4 ms per NemoChonk cycle remains.

Launch gaps depend on the memory clock: 5.6 us per launch at 456 MHz, 3.4 at
1124 MHz. Decoding holds 1124 MHz, so load the GPU before timing small kernels.

The 2026-12-26 run started from plain decode at 14.682 ms/token and MTP at
12.123 (12.023–12.255). The separate three-prompt, 256-output
control went from 17.148 to 12.307 ms/token across the retained changes.
The quality gate passed at +0.00408 nats/token over 3267 gold tokens; both
arms answered 16 retrieval questions correctly. The eight-request MTP edge
smoke passed. On 2026-12-27 the gate with 52 texts passed at
+0.00089 ± 0.00449 over 10,465 tokens, again with all 16 retrieval answers right
(`dd642f974d`, `scripts/nemochonk_quality_gate.py --repeats 2`). These checks do not establish parity with another quantization.

- Keep [one draft when spilling](../../benchmarks/experiments/2026-12-26-nemochonk-spill-depth-dMI2wJaQP2ov.md),
  [remove redundant target weights](../../benchmarks/experiments/2026-12-26-nemochonk-packed-footprint-UoIKmWurkuys.md)
  and [use spare capacity for slots](../../benchmarks/experiments/2026-12-26-nemochonk-lru-slack-X3eu9LNLNRC5.md).
  That plan mapped 16 expert banks into host RAM with 136 device slots each;
  the shared pool replaced it.
- Keep [grouped prompt staging](../../benchmarks/experiments/2026-12-26-nemochonk-grouped-staging-V1k1yU8v5Jur.md)
  and [RDNA3 byte permutations](../../benchmarks/experiments/2026-12-26-nemochonk-grouped-perm-CfIJ8ULieedS.md).
  Reject the [one-column wave](../../benchmarks/experiments/2026-12-26-nemochonk-g32-wave-bS5Gm4oQ3CIP.md).
- **P1/P2:** [82.124% of columns were unused](../../benchmarks/experiments/2026-12-26-nemochonk-sparsity-Cqxo5MZoBqq3.md)
  after sharing in default MTP, but only 2.825% of strips were empty.
  [Both sparse traversals and the dense column control](../../benchmarks/experiments/2026-12-26-nemo-sparse-down-SZqFUFYLOX5N.md)
  slowed public generation. Repeat the mask capture and timing on an available
  `gfx1151` host with the original checkpoint; neither local GPU is Strix Halo.
- **P3:** [Miss-ranked placement](../../benchmarks/experiments/2026-12-26-nemo-miss-ranked-h5qYcsyJoURe.md)
  moved fewer bytes but did not reliably improve both decode modes. The shared
  pool supersedes it: recency now decides across layers.

### Qwen4 35B A3B UD-Q4_K_XL

With BF16 KV, the canonical prompts plus both batteries gave 77.2 tok/s
plain, 131.4 with Q8 MTP and 106.8 with Q8 DFlash2. On canonical prompts
alone, at 512 / 1024 / 4096 input tokens respectively, plain decode reached
76.9 / 76.8 / 73.7, MTP 136.4 / 130.3 / 129.4 and DFlash2 112.4 / 106.6 / 97.1.
DFlash2 spent 2.190 ms/token proposing and 6.618 verifying across the full set.

- **K1:** [Do not promote boundary fusion](../../benchmarks/experiments/2026-12-26-qwen4-k1-boundary-e9LCh8KlwhvM.md).
  One reduction changed decisions; the exact variant did not finish before a GPU reset.
- **K2:** Keep [adaptive width](../../benchmarks/experiments/2026-12-26-qwen4-draft-width-YKSuIh3McXCb.md).
  [Parallel selection](../../benchmarks/experiments/2026-12-26-qwen4-selector-VEUMtyH5DSad.md)
  is [in production](../../benchmarks/experiments/2026-12-26-dflash2-parallel-selector-DBSxTx01QVvJ.md): 9.031 → 8.361 ms/token.
  The W7900 check that blocked it (+24.36% attention, +15.41% Q4_K rows 16)
  slowed after a GPU reset and passed on unchanged code after a reboot. Reboot
  after a reset before trusting a timing.
- **K3:** [Q8 vs BF16](../../benchmarks/experiments/2026-12-26-qwen4-draft-precision-JP8GpbVBnB3x.md)
  compared precision, not independent training. Both Unbound v1.4 sidecars
  declare `gpt2`, mask 248077, mixed taps 20/24/28/32/36 and window 2048.
  SHA-256: Q8 `7edcdaf1c20aa629e2638fbde50310db5f560aa3dabb863cddf47e7bd185ef18`,
  BF16 `f06ee2892f8fb7c7124eb8487c1c36a7739dce41fb295cc6e29f3fe4941b7d5b`.
  Reopen for a compatible, licensed, independently trained draft.
- **C1:** No duplicate target layout. The single raw 417177600-byte Q6_K
  allocation served the one-row and three/four-row pair reductions. The
  DFlash2 trace separately showed 26 `head_q6_k_wmma_m16` launches.
- **C2:** [Reject non-temporal loads](../../benchmarks/experiments/2026-12-26-qwen4-load-hint-2C9UgQrXqM7G.md).
  Reopen IQ prefill with actual IQ expert weights and a measured gap.
- **A1:** On the first 512-token code fixture with 33 outputs, all pending
  narrow writes used `gr_decode_fused`: 80 single-row calls for plain decode,
  156/78 three/four-row calls for MTP and 156/156 for DFlash2. These count
  registry calls including graph capture, not replayed GPU launches. Reads
  without a pending write have nothing to fuse. Reopen shared-memory staging
  only if profiling shows repeated reads dominate the remaining cost.
- **A2:** The host memory-mapped embedding table occupied 11520258048 bytes.
  During DFlash2 gathers, process-wide major fault deltas were 2041 / 272 / 442
  at the three prompt lengths even after the background scan completed. These
  include concurrent work and are not kernel time. Caldera needs a different
  pack; compare on a matching payload before attributing a difference to fusion.

The pinned Carnelian build ran the same 12 canonical token arrays with all
10240 expert slots populated, memory-mapped embeddings, FP16 KV and either
zero proposals or a BF16-derived DFlash2 pack without MTP fallback. Its CLI
reported 89.73 / 89.71 / 89.68 tok/s plain and 146.89 / 147.69 / 141.65 with
DFlash2. This was one pass per arm. The CLI counts the initial round in its
129-token timer. Its two modes agreed on every output, but none matched the
corresponding hipEngine sequence in full. Do not rank engines using these
numbers. Sampled device peaks were 26.02 / 26.68 GiB and peak host resident
sizes were 20.99 / 21.02 GiB, respectively. No Windows Krater result was
inferred from Linux.

## Evidence and scope

Local source: `1c180602471fa89fa57487f3fd51109962aa7d03`. The links below pin
upstream source, not necessarily the builds behind published results. See the
[engine directory](../reference/EXTERNAL-ENGINES.md) for distribution details.

| Engine and snapshot | What to compare | Boundary |
| --- | --- | --- |
| [Caldera](https://github.com/yassinsolim/caldera/tree/49660521b4e6bb4fa73ac746f3b05496fad54fb6), MIT | Basalt-derived HIP implementation across Radeon generations | Same generation does not imply the same matrix instructions, packing or memory budget. |
| [Krater](https://github.com/syntstar/krater/tree/2c474c56aba80ebbc64efe6e858ab66e8257e21b), MIT | Single-request Windows 11 RX 7900 XTX specialization | The author identifies Caldera `b1a4e80` as the parent. Today's Caldera is not the control for that fork. Use the `krater` branch, not inherited `main`. |
| [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast/tree/4ed86c45623a533c13d6f1f7a08aed6107d1cb88), [noncommercial](https://github.com/AlienTekOrigin/Pyroclast/blob/4ed86c45623a533c13d6f1f7a08aed6107d1cb88/LICENSE) | Independent Rust/HIP implementation with CPU experts | Reference only. Do not import its source, tables or tuned constants. Derive experiments from our tensor semantics and measurements. |
| [Carnelian](https://github.com/android-imdad/Carnelian/tree/522d74a60e9e8838fdc65f78abe0e0fa6daa26bf), MIT | Linux `gfx1100` Strata fork, `rx7900xtx` branch | Closest software environment for a discrete-card comparison. Confirm the actual GGUF, draft, switches and kernels before pairing. |

Check the license of each file and model separately before reuse. For any
permitted port, retain notices and cite the exact upstream file and commit.
The campaign does not require redistributing models or copying external code.

## What the public comparisons establish

[Krater's benchmark method](https://github.com/syntstar/krater/blob/2c474c56aba80ebbc64efe6e858ab66e8257e21b/docs/krater/benchmarks.md)
measures a streamed client reply on one stock RX 7900 XTX with a 9800X3D and
64 GB DDR5-6400. It answers a useful user question about complete configurations.
It cannot isolate a kernel improvement:

| Reported comparison | What changes | Control needed |
| --- | --- | --- |
| Qwen4 vs llama.cpp | NVFP4 + DFlash2 vs UD-IQ4_XS + MTP | First compare ordinary autoregressive (AR) decode. Hold target and proposal weights fixed for a draft-kernel test. |
| Mistral 5 Nano vs llama.cpp | Both labelled MXFP4, but only Krater drafts; expert placement and host work matter | Match checkpoint, conversion, CPU threads, host bandwidth and residency. Compare each engine with its own no-draft arm. |
| Muse Glimmer vs llama.cpp | NVFP4 vs Q4_K_M even with DFlash2 on both | Different target arithmetic. Keep as a later portability check, not evidence for Qwen4. |
| Pyroclast vs Krater in the supplied discussion | Different CPU and RAM; prompt time estimated from other prompt lengths | Rerun the same token IDs on the same machine. Do not interpolate first-token latency. |
| Carnelian vs Krater | Linux vs Windows, different packs and task mixes | No direct ordering. Disable optional Loop Transformer computation for equivalent-model runs. |

A context limit is not a processed prompt length. File edits, new code, JSON,
prose and reasoning expose very different draft acceptance. Separate cold
prefill, warm prefix continuation and sustained generation. For a tool session,
record valid calls, retries, tests passed and wall time to a correct result;
report tool execution time separately. Top-token agreement alone cannot show
that a model retained quality.

## Source findings and experiments

### K — Krater: separate per-cycle cost from draft quality

The [change notes](https://github.com/syntstar/krater/blob/2c474c56aba80ebbc64efe6e858ab66e8257e21b/docs/krater/changes.md)
attribute improvements to native kernels, fewer launches and different drafters.
Qwen4 averages public DFlash2 fine-tunes; Mistral blends MTP with EAGLE-3.
The author also reports silent fallback without the Mistral `.mtp` file, slow
expert rewarming after long prompts and a hanging `moe_ffn_parity` test.
Verify loaded sidecars explicitly; do not run that test as a smoke check.

The [DFlash2 implementation](https://github.com/syntstar/krater/blob/2c474c56aba80ebbc64efe6e858ab66e8257e21b/src/models/qwen4exp/decode/dflash2.cpp#L925-L965)
checks for both sets of mix weights and alternates residual and dynamic buffers.
It closes one convolution, normalizes and begins the next in one launch.
That is a more specific proposal than generic kernel fusion. In
[`_forward_layer`](../../hipengine/speculative/dflash2_native.py#L835-L866),
attention output convolution, residual add, normalization, projection and
input convolution are separate. The existing
[`dflash_add_rmsnorm_bf16`](../../hipengine/kernels/hip_gfx1100/speculative/dflash_drafter.py#L281-L306)
already writes both residual and normalized rows. Its presence does not mean
this call site uses it.

- **K1, boundary cost.** Trace the current path, then test the existing
  add-plus-normalization primitive alone where its shape and rounding contract
  match. If that boundary still dominates, separately test closing convolution
  plus residual and normalization. Keep the next projection separate until its
  dependency and register cost are measured. Check both outputs, BF16 rounding,
  aliasing, layer transitions, context reset and replay. Reject a launch-count
  win if added spills or synchronization erase it in the public stream.
- **K2, work per proposal.** [`propose_chain`](../../hipengine/generation/qwen4_dflash2.py#L163-L176)
  looks up eight rows, computes seven head rows, selects, then slices the path.
  A shorter returned chain alone saves no draft forward work. Measure head,
  selection, host transfers and verifier separately. Compare fixed-width
  verification with confidence-based shortening only if verifier savings can
  pay for more rounds. Do not truncate the drafter's attention context by
  analogy. Reconcile proposed, verified, accepted and emitted tokens, including
  bonus tokens, rejected suffixes, EOS and the final partial cycle.
- **K3, draft artifact, separate study.** Only after K1/K2, compare compatible,
  licensed sidecars at fixed target, width and kernels. Record tokenizer,
  target taps, mask token, context window and sidecar hash. A different
  acceptance curve is not a kernel result. Do not treat a blend as available
  just because a project describes it.

Prior art: the [frozen ledger](../../benchmarks/EXPERIMENTS.md) records the
December 18 W7900 Qwen4 Loom Q8 projections and padded Q6_K head as kept.
Use that route when selected, not its predecessor. The [confidence-width win](../../benchmarks/experiments/2026-12-23-dflash2-verify-width-77b9PWuQNGPr.md)
was Qwen3.8-27B on `gfx1151`; neither its threshold nor its gain transfers.

### C — Carnelian: choose by tensor and row count

The [gfx11 settings](https://github.com/android-imdad/Carnelian/blob/522d74a60e9e8838fdc65f78abe0e0fa6daa26bf/engine/include/strata/core/gfx11_extra.hpp)
and the device dispatch must be read together. The [IQ prefill selector](https://github.com/android-imdad/Carnelian/blob/522d74a60e9e8838fdc65f78abe0e0fa6daa26bf/engine/src/prefill/moe_fused_iq.cu#L3712-L3735)
checks the format, a multiple-of-256 reduction dimension, the gfx11 matrix
path and enabled settings. The [decode implementation](https://github.com/android-imdad/Carnelian/blob/522d74a60e9e8838fdc65f78abe0e0fa6daa26bf/engine/src/kernels/cuda/iq_kernels.cu#L1225-L1228)
uses non-temporal loads to limit cache pollution. These are distinct bets:
compute throughput on many routed rows versus cache behavior on a narrow pass.

- **C1, vocabulary head.** [Packing](https://github.com/android-imdad/Carnelian/blob/522d74a60e9e8838fdc65f78abe0e0fa6daa26bf/engine/src/kernels/cuda/native_mmvq.cu#L5256-L5262)
  can skip a second layout for large heads; [dispatch](https://github.com/android-imdad/Carnelian/blob/522d74a60e9e8838fdc65f78abe0e0fa6daa26bf/engine/src/kernels/cuda/native_mmvq.cu#L5872-L5879)
  can try Wave32 lane reductions for wide outputs or multiple columns before
  the packed fallback. hipEngine [already registers](../../hipengine/kernels/hip_gfx1100/qwen4_exp.py#L90-L100)
  Q6_K decode and verify reductions. Inspect actual resident allocations first.
  Compare direct versus packed reads with identical activation arithmetic and
  full logits; measure peak bytes and load time as well as token latency. Keep
  target AR, target verify and the Loom draft head separate. Close as duplicate
  if no extra copy or uncovered shape exists. Do not repeat the December 17
  expanded-Q6_K target buffer experiment rejected below noise in the ledger.
- **C2, expert traffic.** The [Qwen4 production artifact](../model-cards/MODEL-QWEN4-35B-A3B.md)
  uses Q4_K/Q5_K gate-up and Q5_K/Q6_K down, not IQ4_XS experts. Do not infer
  an IQ route from the embedding format. First capture actual route counts with
  `scripts/qwen4exp_moe_routing_distribution_capture.py`. On a bandwidth-bound
  selected expert kernel, change only the weight-load hint; verify generated
  instructions and compare cold experts with repeated experts across rows.
  Bypassing cache can lose on reuse. Only open an IQ prefill experiment with
  a supported matching artifact and a measured gap; compare fused dequantization
  with the current path at matched tokens per expert, including ragged tails.

### A — Caldera: check which fusion actually runs

The [single-row gfx11 path](https://github.com/yassinsolim/caldera/blob/49660521b4e6bb4fa73ac746f3b05496fad54fb6/src/models/qwen4exp/kernels/hc_fp8_mix.cu#L1706-L1745)
checks occupancy before launching a persistent hyper-connection kernel. It
combines normalization, down projection, injection, up mixing and optional
activation quantization. Otherwise it dispatches separate stages specialized by
row count. The [shared-memory tile](https://github.com/yassinsolim/caldera/blob/49660521b4e6bb4fa73ac746f3b05496fad54fb6/src/models/qwen4exp/kernels/hc_fp8_mix.cu#L1054-L1074)
is not evidence that the persistent single-row path uses that tile. Follow the
launch, not the latest commit title.

- **A1, route coverage.** Our [runner](../../hipengine/runtime/qwen4_exp_runner.py#L4262-L4300)
  already checks raw Q8_0 weights, pending writes, geometry, barrier scratch and
  registration for a [fused implementation](../../hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip#L3657).
  Count selected variants by row count and fallback reason in AR and verify.
  If already fused, do not rebuild it. If the remaining time is repeated reads,
  test staging a reused normalized tile in local data share (on-chip shared
  memory) on the measured multirow path only. Record memory transactions,
  occupancy, barrier time and spills. Preserve injection, mixed taps and all
  published mirrors. Never introduce an unbounded cross-block wait.
- **A2, system comparison.** [Caldera vs radiance](https://github.com/yassinsolim/caldera/blob/49660521b4e6bb4fa73ac746f3b05496fad54fb6/docs/benchmarks/vs-radiance.md)
  separates speculative and ordinary decode and reports host as well as device
  memory. It changes packs with capacity and can place the n-gram table in RAM
  or on SSD. Record table placement, warm state and page faults before blaming
  prefill kernels. Keep native RDNA4 FP4/FP8 results out of a gfx11 ceiling.

### P — Pyroclast and Krater: distinguish sparsity from offload

Pyroclast's [expert layout](https://github.com/AlienTekOrigin/Pyroclast/blob/4ed86c45623a533c13d6f1f7a08aed6107d1cb88/src/nemochonk/experts.rs#L9-L39)
uses the same weight representation in host and device memory. Its CPU path
reads only down columns with nonzero inputs. [Krater's expert interface](https://github.com/syntstar/krater/blob/2c474c56aba80ebbc64efe6e858ab66e8257e21b/src/models/mistral5/experts.hpp#L38)
also describes column storage. That observation applies independently of where
experts live. Our [model contract](../../hipengine/models/nemochonk.py#L367)
requires squared ReLU; it does not justify skipping small nonzero activations
or applying the same rule to Qwen4.

- **P1, measure before repacking.** Instrument [small-row expert reuse](../../hipengine/runtime/nemochonk_device.py#L113-L146)
  after clamping, squaring and BF16 conversion. For each selected expert and
  layer, record active columns per row, their union across rows, completely
  zero strips and bytes touched at transaction granularity. Weight by observed
  expert calls. The [current accumulation loop](../../hipengine/kernels/hip_gfx1151/nemochonk.hip#L4239-L4274)
  loads weight strips once for several rows. A column can be omitted from a
  shared load only when **every** participating row has zero there. A high
  scalar zero fraction can coexist with almost no empty strips.
- **P2, conditional implementation.** First test skipping entirely empty strips
  without repacking if the trace supports it. For scattered zeros, separately
  evaluate column storage with a dense traversal control, then add exact-zero
  selection. Include mask construction, scales, address generation, reduction,
  packing time and peak memory. Require lossless weight round-trip, finite
  inputs, all-zero/all-live/mixed cases, disjoint and overlapping row masks,
  repeated expert IDs and unchanged router weights. Retain the dense route
  for shapes where packing or divergence costs more than saved traffic.
- **P3, deferred discrete-card study.** Pyroclast [times CPU work](https://github.com/AlienTekOrigin/Pyroclast/blob/4ed86c45623a533c13d6f1f7a08aed6107d1cb88/src/engine.rs#L559)
  and [distinguishes draft and target residency](https://github.com/AlienTekOrigin/Pyroclast/blob/4ed86c45623a533c13d6f1f7a08aed6107d1cb88/src/nemochonk/graph.rs#L18-L45).
  Its NemoChonk graph explicitly notes unsuccessful expert lookahead. Do not
  assume prefetch helps. hipEngine's [generator](../../hipengine/generation/nemochonk.py#L452)
  now also runs on `gfx1100`. Unified memory is not a PCIe offload
  benchmark. The W7900 capacity miss triggered the study above.
  Compare static placement, then measured-cost placement at fixed capacity;
  log CPU/GPU overlap, transfer bytes, pinned RAM, evictions, queue waits and
  first decode after long prefill. Preserve every selected expert. Test failed
  transfers, cancellation and slot reuse before publishing a placement change.

Coordinate P1/P2 with the [NemoChonk campaign](NEMOCHONK-OPTIMIZATION.md);
do not count the existing expert deduplication as a new win.

## Execution board

| Order | Baseline and protected cases | Decision record |
| --- | --- | --- |
| 0 · lock inputs | Separate W7900, RX 7900 XTX and 8060S records. Pin host, power state, driver, compiler, revisions, files, template, KV policy, memory placement and sidecars. | Manifest, admission and actual route; mark unavailable engines or shapes explicitly. |
| 1 · Qwen4 `gfx1100` | Production AR, MTP and explicit DFlash2, same UD-Q4_K_XL target. Trace K1/K2, C1/C2 and A1 in the same baseline. | Per-stage wall and GPU time, launches, idle gaps, bytes, acceptance by position and committed tokens per cycle. |
| 2 · NemoChonk `gfx1151` | [Pinned checkpoint](../model-cards/MODEL-NEMOCHONK.md), AR and MTP; single request and shared expert rows. | P1 histogram and traffic bound; proceed to P2 only if savings survive row sharing. |
| 3 · independent comparisons | Prefer Carnelian on the same Linux card if inputs match. Use Caldera for A2; Windows-only and mismatched payloads remain configuration studies. | Per-case evidence, exclusions and unresolved confounds. No pooled cross-host ranking. |
| 4 · implement by gap | Pick the largest recoverable stage, one mechanism per experiment. Protect long prompts, warm continuations and concurrent requests. | Keep, reject, duplicate or blocked with reason and reopening condition for each item. |

### Baseline entry points

Set `QWEN4_TEST_TARGET` and `QWEN4_TEST_DFLASH2` to the local target and draft
paths accepted by `LLM`, `QWEN4_ROOT` to the GGUF model root, `NEMO_ROOT` to
the original snapshot and `OUT` to an existing scratch directory. Run on the
named host only. These are starting probes, not evidence that a gate passed.

```bash
# gfx1100: canonical AR and a provider/ownership smoke test
uv run python scripts/qwen4exp_canonical_ar_bench.py hipengine \
  --model-root "$QWEN4_ROOT" --backend hip_gfx1100 --output "$OUT/qwen4-ar.json"
uv run pytest -q tests/test_unit_qwen4_dflash2.py tests/test_live_qwen4_dflash2.py
# gfx1151: generator diagnostic, not a replacement for public-path timing
uv run python scripts/nemochonk_bench.py --model "$NEMO_ROOT" \
  --backend hip_gfx1151 --decode-tokens 128 --repeats 3
```

Export the test variables; a skipped live test is not a route confirmation.
Use the [live test](../../tests/test_live_qwen4_dflash2.py) for the explicit
provider and `device_hc_mixed` handoff. For timing, run `LLM.generate()` or
`hipengine serve` with the corresponding plan and confirm what ran. Do not
substitute the smoke prompt for a workload. Build an adapter if an external
server cannot yet return the required counts or timer boundaries.

### Measurement and stopping rules

- Follow the [cross-engine protocol](../CROSS-ENGINE-PROTOCOL.md#2-canonical-throughput-protocol):
  exact Qwen4 fixture IDs, or verified round-trip; greedy, thinking off, no
  template or cache reuse for cold rows. Keep 512, 1024 and 4096 separate.
  First sample belongs to prefill; measure 128 subsequent transitions. Use
  model-native tokenization for NemoChonk, never Qwen token IDs. Record prompt
  evaluation and client wall separately. Exclude mismatched or truncated cases
  with reasons. Do not turn a missing timing field into zero.
- Add the full `mtpbench` suite and heldouts for speculative runs. Keep the
  long-prompt, prefix-hit and multi-request cases separate. Report total
  decode wall divided by committed tokens, not accepted drafts per second.
  Separate draft, verify, commit/rollback and host gaps; do not sum overlapping
  spans. Compare against true AR and the current best applicable production
  route. Count useful completed work, including failed requests and retries.
- Follow [OPTIMIZATION](../OPTIMIZATION.md): warm JIT before `rocprofv3`,
  include HIP runtime traces, then time without profiling. Record stage ms,
  matched comparator or hardware bound, projected recoverable ms and share of
  the gap before editing. Search both experiment ledgers again. With DUODISCOVER,
  preserve route locality, validate winners and a seeded correct reject on the
  full workload, and stop pruning if replay rankings fail. Use direct runs for
  a single candidate. Alternate order, warm up, measure at least three times
  per arm, report medians and spread; calibrate small differences with A/A.
  Apply the documented large-gap rule and pivot after three flat iterations.
- Run the [operator and promotion gates](../EXECUTION-PROFILES.md#4-the-production-quality-gate).
  Test every arithmetic variant against float64 with declared quantization,
  tile boundaries and ragged tails. Check same-schedule determinism, finite
  state, cancellation, neighbor replacement and rollback. Preserve strict and
  unfused fallbacks, registry dispatch and `KVLiveSpans`. At promotion run
  `scripts/quality_gate.py` where supported plus the uncovered task and ownership
  checks. Exact comparisons require identity; cross-arithmetic divergence is
  diagnostic. Different quants require separate quality characterization.
- Before landing a kernel or dispatch win run `scripts/perf_regression_check.py`
  against the per-GPU baseline. Confirm the public default selects it, refresh
  the accepted baseline and record one [experiment](../../benchmarks/experiments/README.md)
  per decision. Delete neutral or losing code. Publish benchmark rows only
  through [BENCHMARK](../BENCHMARK.md). Close this campaign when every item has
  a disposition and evidence or a concrete blocker, not when a proxy improves.
