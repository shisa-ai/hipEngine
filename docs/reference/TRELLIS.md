---
status: current
owns: Trellis weight quantization research, EXL3 implementation sequence and FITQ 2.0 comparison design.
---
# Trellis weights: EXL3 first, FITQ 2.0 as a challenger

Start with native EXL3 safetensors and the upstream converter. Evaluate FITQ 2.0
on the same source weights before investing in a second full runtime. The
question is whether FITQ saves meaningful request time at comparable quality
and memory on gfx1100 or gfx1151. Track time to produce a usable checkpoint
separately: faster conversion alone could still help our model releases.

**Research status, 2027-01-02.** No trellis weight loader, decoder or encoder
was found in hipEngine. The [kernel catalog](../KERNELS.md) and
`hipengine/dispatch/kv.py` describe related packed arithmetic and Hadamard KV
paths, not weight-format support. The sources below document upstream designs.
We have not run a matched EXL3/FITQ comparison or established a winner. This
is a campaign plan, not a supported-format list or a production policy.

## What would change the decision?

- **Bring up MoE without converting first.** On gfx1151 use an existing
  [Qwen3.8-Flash-Next EXL3 pack](https://github.com/jaedync/crucible-strix-halo/blob/main/docs/models/flash-next.md)
  (4.05 bpw on a 128 GB host or 3.05 bpw on a 96 GB host). Pin the pack,
  verify its layout and compare with Crucible on the same host without drafting.
  This tests loading and execution, not conversion cost or matched FITQ quality.
  Keep [Agnes pack extraction and rotated INT4 comparisons](../AGNES-3.1-PRO-CAMPAIGN.md)
  separate from this first test.
- **Compare conversions.** Pick one supported dense model and one mixture-of-experts
  (MoE) model from our own releases. Pin a BF16 source, tokenizer, template,
  calibration sample and disjoint evaluation set. First target 3.5 bits per
  weight (bpw); expand to 2.5, 3.0 and 4.0 where the memory budget warrants it.
- **Compare like sizes.** Match actual checkpoint bytes, including head,
  embeddings, scales, uncompressed tensors and auxiliary heads. Report effective
  bpw (8 × weight-file bytes / source parameter count), resident bytes after
  repacking and peak memory at the same context and concurrency. If sizes differ,
  bracket the budget with adjacent recipes rather than declaring a nominal tie.
  Keep existing GGUF Q/IQ and available ParoQuant releases as practical controls.
- **Screen quality before optimizing.** Evaluate each pack with reference
  reconstruction, then with the intended activation arithmetic. Measure gold-text
  negative log-likelihood and paired task outcomes against BF16 and each other:
  Japanese, English, code, reasoning, tool use and long context. Report subgroup
  regressions and uncertainty. Follow [model evals](MODEL-EVALS.md) and the
  [profile gates](../EXECUTION-PROFILES.md); logit divergence and top-1 agreement
  help locate errors but do not establish comparable quality. An inconclusive
  comparison is not evidence of equivalence.
- **Screen speed cheaply.** Compare representative dense and routed projections
  including transforms, activation packing and reduction. Test one-row decode,
  several verification rows and prompt batches. If promising, build a complete
  FITQ path for the pilot model before generalizing. Don't infer serving gains
  from integer instruction throughput or different engines' published numbers.
- **Decide per workload and device.** Before timing, record the primary request
  mix, minimum useful latency saving and quality tolerances for that release.
  Use paired, interleaved repeats after warmup on the same host, fixed prompts,
  output lengths, KV settings and concurrency. Report median paired improvement
  and a confidence interval across runs. Prioritize full FITQ support when the
  interval clears the useful saving and quality stays within tolerance at the
  same memory budget. If only prefill wins, scope the claim to prompt-heavy
  workloads. Otherwise keep EXL3 first. This prioritizes engineering work; it
  does not restrict which checkpoints a capable implementation may load.

Record prompt throughput, time to first token, decode tokens/s, total request
latency and concurrent throughput separately. Start without speculation; repeat
with the same draft policy and report acceptance if relevant. Confirm the
actual route through `hipengine.LLM.generate()` or `hipengine serve`. Compare
against the best available same-host engine as well as our own controls. Follow
[benchmark reporting](../BENCHMARK.md) and [optimization](../OPTIMIZATION.md).

## Offline conversion for our releases

Use isolated upstream environments. Keep Torch and encoder dependencies out of
inference. These are illustrative commands from upstream documentation, not
local test results. Use fresh output and work directories for each recipe.

```bash
# From ExLlamaV3; start without layer promotion.
python convert.py -i ./source-bf16 -o ./exl3-35 -w ./work-35 -b 3.5 -hb 6
# From an environment with the FITQ 2.0 converter.
fitq convert ./source-bf16 ./fitq-35-fast --bpw 3.5 --fast-conversion --eval
fitq convert ./source-bf16 ./fitq-35 --bpw 3.5 --eval
```

Record converter revision, command, hardware, calibration tokens and seed,
wall time by stage, GPU-hours, peak host/device memory, scratch storage, output
size and evaluation time. Separate cold conversion from reuse of calibration
artifacts. Use a common external evaluation even when a converter runs its own.
Our concern with ParoQuant is the cost of learning rotations repeatedly; neither
post-training approach guarantees a cheap search on our hardware.

| Converter | First comparison | Optional quality work |
| --- | --- | --- |
| [EXL3](https://github.com/turboderp-org/exllamav3/blob/master/doc/convert.md) | Layerwise Hessians (error sensitivity) and fused Viterbi path search. `--bits` targets an average; `--resume` uses the work directory. | Compare `--hq` at matched bytes, then `--moe_affinity_eps` for routed calibration. Control `--head_bits`, `--embed_bits`, `--mtp_bits`, `--vision_bits` and `--ngram_bits` explicitly. Use `--recipe` or [self-calibration](https://github.com/turboderp-org/exllamav3/blob/master/doc/optimize.md) for custom allocation. |
| [FITQ 2.0](https://github.com/Morrowmake/fitq/blob/main/docs/CONVERTING.md) | `--bpw` or `--size`; compare fast and standard. Fast reduces search or sensitivity work but still computes output sensitivity using backward passes. | Test `--calib`, optional `--personalize` on curated training examples, then `--heal` separately. Never tune on evaluation prompts. |

Smooth **model** sizing comes from mixing discrete tensor rates, not arbitrary
precision in every tile. For example, [Crucible's reconstruction](https://github.com/jaedync/crucible-strix-halo/blob/main/docs/EXL3_FORMAT.md)
identifies 5-bit QKV and 3-bit expert down weights in one 3.05 bpw release.
For MoE, test spending more on attention and shared experts before increasing
every routed expert. Report bytes touched per token as well as total size.

## What the runtime has to decode

A scalar quant selects a value per weight within a group. A bitshift trellis
uses overlapping windows of the packed stream. The encoder searches for a
sequence that reconstructs the weights well; the GPU can read windows in
parallel without running that search. Rotations spread outliers before encoding.
For a rotated linear layer, apply the input signs/scales and Hadamard transform,
multiply by the decoded matrix, then apply the output transform and scales.
Derive ordering, normalization, padding and rounding from each format.

| Contract | EXL3 | FITQ 2.0 |
| --- | --- | --- |
| Storage | HF safetensors groups: `trellis`, `suh`, `svh` and codebook markers. For integer rate b, int16 `[K/16,N/16,16*b]` for K inputs and N outputs. | [Specification](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md): sharded safetensors, `fitq_manifest.json`, config pointer. Parse `packed`, `packedrow`, 8-bit and exact tensors separately. Legacy 1.0 `.fitq` is incompatible. |
| Decoder | 16×16 tiles, circular 16-bit windows ending at each symbol, MSB-first in little-endian words, fragment permutation. Cover `mul1`, `mcg`, `3inst`; test fractional schedules separately from integer 1–8 bpw. | 15 trellis codes from 0.5–6 bpw plus a separate 8-bit option. Validate U32 streams, signs, row scales and layout against the [reader](https://github.com/Morrowmake/fitq/tree/main/reader2) and [vectors](https://github.com/Morrowmake/fitq/tree/main/vectors_v2). |
| Candidate AMD arithmetic | Reconstruct packed FP16 for `v_dot2_f32_f16` with FP32 accumulation and FP16 wave matrix multiply-accumulate (WMMA) for prefill. Also test INT8 on eligible `mul1` layers. | Decode directly to INT8. Compare high-precision activations with packed INT8 dot4 and INT8 WMMA including activation scaling, rounding and clipping. |

INT8 is not unique to FITQ. ExLlamaV3 has [INT8 activation GEMV](https://github.com/turboderp-org/exllamav3/blob/master/exllamav3/exllamav3_ext/quant/exl3_gemv_int8_kernel.cuh)
and [ROCm INT8 prefill](https://github.com/turboderp-org/exllamav3/blob/master/doc/env_vars.md).
Its [fused MoE implementation](https://github.com/turboderp-org/exllamav3/blob/master/exllamav3/exllamav3_ext/quant/exl3_moe.cu)
reports equal INT8 and FP16 WMMA throughput on gfx11 and defaults to FP16
there. That says nothing about the relative speed of dot4 and dot2 decode.
Compare FITQ against the fastest quality-qualified EXL3 path for each shape,
including unpacking, activation conversion and memory traffic. Check which
kernel ran. Use each format's own decoded-weight reference to separate
quantizer loss from runtime error; tile dimensions alone do not imply compatible streams.

## Implementation sequence

1. **EXL3 fixtures and CPU reference.** Pin upstream code and a real checkpoint.
   Save reproducible fixture recipes, not model weights. Check wraparound,
   word boundaries, permutation, marker defaults and mixed rates. Compare exact
   reconstructed tiles and transformed matrices with upstream. Test malformed
   metadata, missing auxiliaries and incompatible geometry. Use float64 as the
   operator reference and reproduce intermediate rounding separately.
2. **Native loading and dense decode.** Group tensors once at load time. Keep
   packed storage resident; verify any reorder preserves decoded tiles. Register
   separate transform, decode and multiply primitives, then fused Wave32 paths
   on gfx1100 and gfx1151. Start with one real `mul1` projection and H128
   (128-wide Hadamard) where specified. Test other geometries explicitly.
3. **Complete a public model path.** Cover attention, feed-forward layers,
   head and embeddings including unquantized exceptions. Test small batches,
   prompt WMMA and split execution. Share transformed inputs only when the
   full input transform agrees. Verify same-schedule determinism and route
   selection, not just a standalone kernel result.
4. **Routed experts and coverage.** Group mixed-rate gate/up/down weights,
   test routing and reduction, then paired projections, multi-token prediction
   and row-addressable tables as required. Keep GGUF extensions a separate
   importer; never require conversion to GGUF for native checkpoints.
5. **FITQ pilot.** Start with official conformance vectors and offline quality.
   Reuse loading, scheduling and test infrastructure, not EXL3 bit extraction.
   Validate the INT8 path against the high-precision path before the paired
   request comparison above. Expand coverage only where justified.

Use the [architecture](../ARCHITECTURE.md) registry keys `(backend, layer,
quant, variant)` with distinct quant families, raw device pointers and unfused
fallbacks. Select by capabilities, not model identity. Name missing support
rather than silently expanding weights or changing the requested profile.

## External implementation map

Use these as reading pointers. Pin file revisions and check licenses before
porting. The [engine survey](EXTERNAL-ENGINES.md) covers broader serving tradeoffs.

| Source | Read for |
| --- | --- |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) · [checkpoints](https://huggingface.co/collections/turboderp/exl3-models-67f2dfe530f05cb9f596d21a) | Canonical converter, reconstruction and upstream CUDA/Linux ROCm Wave32 baseline. |
| [strix-trellis](https://github.com/hyukudan/strix-trellis) | NumPy reference, mapped loader, C ABI, H128, gfx1151 small-row decode and prefill. Distinguish operator-only expert tests from dense integration. |
| [Crucible kernels](https://github.com/jaedync/crucible-strix-halo/tree/main/engine/exl3/kernels) · [metadata](https://github.com/jaedync/crucible-strix-halo/blob/main/docs/EXL3_CHECKPOINT_METADATA.json) | `codebook.h`, `lane_window.h`, `sub2_mul1.h`, ordered GEMV and paired/MoE WMMA. Study eight weights per lane and column-block repacking on gfx1151. |
| [Carnelian HIP](https://github.com/android-imdad/Carnelian/blob/rx7900xtx/engine/src/kernels/cuda/exl3_kernels.cu) · [parity](https://github.com/android-imdad/Carnelian/blob/rx7900xtx/engine/src/kernels/exl3_gpu_parity.cpp) · [encoder](https://github.com/android-imdad/Carnelian/tree/rx7900xtx/terminal/tools/trellis) | gfx1100 packed integer codebook arithmetic and routed experts, not evidence of general checkpoint support. |
| [Kyojin HIP MMA](https://github.com/Yamz-Labs/kyojin/blob/main/kyojin_core/ext/csrc/hip/hip_mma.cuh) · [quant kernels](https://github.com/Yamz-Labs/kyojin/tree/main/kyojin_core/ext/csrc/quant) | CUDA fragment adaptation, matrix instructions and large MoE layouts. |
| [ranma.cpp](https://github.com/saturnsky/ranma.cpp/blob/ranma/docs/ranma/exl3.md) · [converter](https://github.com/saturnsky/ranma.cpp/blob/ranma/conversion/exl3.py) · [C decoder](https://github.com/saturnsky/ranma.cpp/blob/ranma/ggml/src/ggml-exl3.c) | Custom GGUF types and metadata, unchanged tile bytes in a new order, `rot_in`/`rot_out` and `MUL_MAT_HAD`. Not stock GGUF compatibility. |
| [Rulith](https://github.com/rulith-dev/rulith-inference/tree/main/patches/files/ggml/src) | Integration, not independent corroboration: [Crucible GEMV](https://github.com/rulith-dev/rulith-inference/blob/main/patches/files/ggml/src/ggml-cuda/vendors/crucible/exl3_gemv.h), [Kyojin dequant](https://github.com/rulith-dev/rulith-inference/blob/main/patches/files/ggml/src/ggml-cuda/vendors/kyojin/quant/exl3_dq.cuh), [ranma CPU](https://github.com/rulith-dev/rulith-inference/blob/main/patches/files/ggml/src/ggml-exl3.c). |
| [exl3xpu reference](https://github.com/sybil-solutions/exl3xpu/blob/main/exl3xpu/ref.py) | Readable offline PyTorch oracle and independent Intel implementation. |
| [REXL3](https://github.com/REXL3/REXL3) ([AGPL-3.0](https://github.com/REXL3/REXL3/blob/main/LICENSE)) · [vllm-exl3](https://github.com/vcruz305/vllm-exl3) | Rust/CUDA model packing on GB10 and mixed-rate routed-expert integration into compatible vLLM forks respectively. |

## Other quantization work

Keep the encoder independent of the inference format. An improved allocation
or rounding rule needs no new runtime if it emits the same supported bytes and
metadata. Verify this by loading its output in the original engine.

- [QTIP paper](https://arxiv.org/abs/2406.11235) and [bitshift code](https://github.com/Cornell-RelaxML/qtip/blob/main/lib/codebook/bitshift.py):
  research basis for EXL3. Study state size, vector dimension, tile geometry,
  lookup tables, hybrid codes, 3INST and 1MAD. Arbitrary QTIP configurations
  are not EXL3 checkpoints.
- [YAQA](https://github.com/Cornell-RelaxML/yaqa-quantization) and [paper](https://arxiv.org/abs/2505.22988):
  approximate how rounding affects full-model predictions rather than just
  layer reconstruction. Explore after calibration and allocation experiments;
  writing EXL3-compatible output would require integration.
- [VTQ](https://github.com/velri-inference/vtq-research): 1.5–6 bpw, 16×256
  supertiles. Compare access patterns; research repository is GPL-3.0.
- [S4X-RPQ](https://github.com/palmfuture/s4x): early 2.5–4 bpw vector trellis
  and INT8 kernels for CUDA and gfx1200, not evidence for our RDNA3 targets.
- [Knapsack Trellis Quant (KTQ)](https://git.stilldeadco.de/ktquant/ktq-research):
  study how sensitivity estimates and a knapsack solver allocate fine-grained
  per-tensor rates under a byte budget. The [Radiance plugins](https://git.stilldeadco.de/ktquant/radiance-ktq)
  ([Apache-2.0](https://git.stilldeadco.de/ktquant/radiance-ktq/src/branch/main/LICENSE))
  target gfx12, not our gfx11 GPUs.
- [GLQ](https://github.com/cnygaard/glq) ([GPL-3.0](https://github.com/cnygaard/glq/blob/main/LICENSE)): 2–8 bpw mixed trellis and E8 lattice
  options. Useful for comparing tensor-specific codebooks. Lattice vector
  quantization alone, like learned rotations alone, does not imply a trellis.
