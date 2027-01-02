---
status: current
owns: Agnes 3.1 Pro on Strix Halo: GGUF conversion, SSD n-gram experiments and 256K vision plus speculative decoding acceptance plan.
---
# Agnes 3.1 Pro on Strix Halo

**Plan, 2027-01-02.** Build our own `qwen4exp` GGUF from the [original BF16 checkpoint](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro). Start with Q4_K gate/up and Q5_1 down, not a new binary format. This exercises Flash-Next's optimized expert shapes and leaves an estimated **19.55 GiB** with INT8 KV for additions to the text budget. No Agnes weights have been run here. Neither the fit nor the fastest quant is established.

**Done means** one request on gfx1151 with 262,144 total positions (image tokens, prompt and generated answer included), the vision tower resident, actual image processing and verified speculative generation in the same run. Stay within 120 decimal GB of shared memory, with only the n-gram table backed by SSD during inference. Demonstrate quality, peak usage and time to a correct answer through `hipengine serve` or `LLM.generate()`. A text-only run, a context allocation or a silent fallback to ordinary decoding does not count.

## What transfers from Flash-Next

Compare the [Agnes config](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro/blob/main/config.json) with [our geometry declarations](../hipengine/loading/qwen4_exp_gguf.py). Both use hidden width 2,560, four residual streams of rank 320, 512 experts with ten selected plus one shared, width 640, and vocabulary 248,320. Each group of four blocks has three gated delta layers (16 key and 48 value heads, dimension 128) and one global sparse attention layer (24 query and two KV heads, dimension 256; four index heads, compression 4, budget 2,048).

- Agnes has 56 trunk blocks, not 48. Declare the geometry independently of any optional multi-token prediction (MTP) block. Resolve from capabilities and metadata, not the name or a weight hash. Test both existing geometries too.
- Check YaRN factor 4, original window 262,144 and declared limit 1,000,000 against reference positions even inside our target window. Check multimodal rotary sections, tokenizer, stopping IDs, template, thinking and tool calls. Trace the source's PLE layer ID 2 to actual tensor placement before mapping to GGUF's zero-based convention. Verify hash seeds, head offsets, padding, image boundaries and incremental history.
- Converters report blocks 20–23 repeated at 24–27 and 28–31 (zero-based). Verify each corresponding tensor before and after quantization, including scales and layout. Bind identical immutable bytes once; allocate independent recurrence, convolution, KV, sparse index and rollback state for every logical use. Compare shared vs unshared execution exactly and test cleanup. All 56 passes still run.
- Reuse the [runner](../hipengine/runtime/qwen4_exp_runner.py), [sparse attention](../hipengine/runtime/qwen4_exp_batch_qsa.py) and [PLE staging](../hipengine/loading/qwen4_exp_materialize.py) where supported. A local registry probe found `int8_per_token_head` on gfx1151 after importing `hipengine.kernels.hip_gfx1100.qwen4_exp` before backend registration, but not with backend loading alone. Test clean-process startup, writer, gather and attention through the public path before counting the saving.

## Conversion survey

We build our own GGUFs, and llama.cpp is not a control for this campaign (lead decision, 2027-01-02). This table is for techniques; [the next section](#existing-amd-code-and-agnes-packs) lists what we could reuse on AMD. These are publisher descriptions, not comparable benchmarks. Disk totals, trunk sizes and device residency are different quantities.

| Conversion | Technique worth testing | Role here |
| --- | --- | --- |
| [Me-Daniel GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF) | 67.4 GB trunk: IQ3_XXS gate/up with IQ4_XS edges, IQ4_NL down and separate 28.8 GB IQ4_NL table. 46.5 GB variant uses importance-weighted Q2_0 down, IQ2_S/IQ1_S gate/up and late down scaling. Joint rounding across passes may break sharing. | Mixed low-bit gate/up layouts, if memory forces us below Q4_K. |
| [sojufx NVFP4](https://huggingface.co/sojufx/Agnes-3.1-Pro-NVFP4) | Group-16 experts with matched gate/up outer scales, MXFP8 projections/shared/head, BF16 sensitive tensors, global-scale E4M3 table. Reports 129.1 GiB disk and 69.4 GiB resident after sharing. | First NVFP4 alternative. Study loop sharing and Agnes DFlash2; Spark throughput does not predict Radeon speed. |
| [timbuksu FLARE](https://huggingface.co/timbuksu/Agnes-3.1-Pro-NVFP4-FLARE-src) | Pools activation statistics across all three uses for Hessian-based GPTQ, block-16 ordering, quadratic scale search and aligned fused scales. Reports 11.27 GiB saved by sharing. | Adapt pooled calibration to GGUF; verify equal outputs of the encoder for tied weights. |
| [sakamakismile NVFP4](https://huggingface.co/sakamakismile/Agnes-3.1-Pro-NVFP4) | Expert-only W4A16, E4M3 block scales and FP32 projection scales. 193.68 GB including original 102.4 GB BF16 table. | Isolate expert loss. Do not copy the pinned-host-table deployment on unified memory. |
| [d0p3 Basalt](https://huggingface.co/d0p3/Agnes-3.1-Pro-NVFP4-Basalt) | 110 GiB pack, NVFP4 experts, Q6_K dense with Q8_0 for incompatible rows, IQ4_NL direct SSD reads, learned expert profile, vision and remapped DFlash2 taps. | Compare direct reads and tap mapping; no need to adopt Basalt's container or expert offload. |
| [Dyluhn KTQ Radiance](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-KTQ-5.0bpw-radiance) | K5 MAD codebook, lossless `ktq_eblock` BF16 table (95.37 to 68.01 GiB), four-stream mean taps and shared output reranking. 159.76 GiB container. | Lossless random-access control and draft design; patched dual gfx1201 deployment differs from ours. |
| [Baekpica hVQ](https://huggingface.co/Baekpica/Agnes-3.1-Pro-VQ-GGUF) | 5.625 bits/weight, sign-split four-weight code with residual book and Hessian error feedback, unique blocks, Q8_0 body, FP8 table. Reports 1.011 perplexity ratio on 53,261 held-out tokens. | Quality comparator; codebook kernels would need their own speed evidence. |
| [0xref FiskQ](https://huggingface.co/0xref/Agnes-3.1-Pro-FiskQ-GGUF) | Hessian rounding, scale/code search, SwiGLU equalization and end-to-end KL recovery. NearLossless proposes IQ4_XS/IQ4_NL, Q8_0 dense, Q6_K head and lossless BF16 table; lower tiers reduce gate/up bits. | NearLossless files were published 2027-01-02 (82.4 GB, two parts); lower tiers were still pending. |

## Existing AMD code and Agnes packs

Checked 2027-01-02 by reading sources and cards; nothing here was run locally. All speed and quality figures are the authors' own, on different prompts. Record the source commit when porting and keep the license notices.

| AMD code | License, target | What we can use |
| --- | --- | --- |
| [Agnes program for Halogen Loom](https://github.com/peonist-ai/textiles/tree/main/programs/Quat3rnion/agnes-3-1-pro) (`0982e71`) | Apache-2.0 with MIT parts, gfx1151 | The only complete Agnes implementation we found for our chip: loop sharing, recurrent, sparse attention and residual-mixing kernels, rotated INT4 experts, SSD table reads, DFlash2 with remapped taps, vision. Kernels are Loom text, not HIP, so port the method. Reports 31.1 tok/s weighted single-stream decode with drafts and about 1,050 tok/s prompt reading at 32K, in a 131,072-token context. |
| [Crucible](https://github.com/jaedync/crucible-strix-halo/tree/main/engine/exl3) | Apache-2.0, gfx1151 | HIP EXL3 kernels already shaped for Flash-Next. Its [4.05 bpw Flash-Next pack](https://github.com/jaedync/crucible-strix-halo/blob/main/docs/models/flash-next.md) reports 81.2 tok/s with MTP and 2,367 tok/s prompt reading at 16K. Its README lists no Agnes support. First source for an EXL3 port. |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (`a7c9ade`) | MIT, RDNA Wave32 | Offline converter and reference output. Knows `qwen4_exp`, including the n-gram table, but not the Agnes architecture name, so the config needs the usual alias. Its INT8 expert path is off by default on gfx11. |
| [Kyojin](https://github.com/Yamz-Labs/kyojin) (`67ebfa2`) | MIT, gfx1151 | Second HIP EXL3 implementation with a Flash-Next path. README does not mention Agnes. |
| [strix-trellis](https://github.com/hyukudan/strix-trellis) (`a34516b`) | Apache-2.0, gfx1151 | Hadamard, decode and 1–8 row kernels with a CPU reference. Routed-expert paths are tested as operators only. |
| [Caldera](https://github.com/yassinsolim/caldera/blob/c969038794367217e98ce8b35bef250e45bd5055/src/kernels/cuda/exl3_kernels.cu) (`c969038`) | MIT, gfx1151 and other Radeons | HIP routed-expert kernels for EXL3, with a split for our 640-wide experts and Strix Halo measurements. Read beside Crucible before an EXL3 port: fusing the following stages into its multi-row expert kernel cost 3% on Strix Halo in one drafting test. |
| [NemoChonk FITQ 2.0 engine](https://github.com/BeebroxAI/nemochonk-engine-fitq2) (`3aca890`) | Apache-2.0, gfx1201 and gfx1151 | HIP routed experts for FITQ 2.0 with a Strix Halo version, beside EXL3 ones. Reports 67.3 against 62.6 tok/s for one chat on two R9700 and Strix Halo, in separate sessions. First source if we choose FITQ. |
| [FITQ 2.0 converter](https://github.com/Morrowmake/fitq) (`9468988`) | Apache-2.0, RDNA3 and RDNA4 | Knows `qwen4_exp`, but the Agnes config says `agnes_pro`, so it needs an alias. Its handling of repeated blocks is unchecked. |
| [radiance-ktq](https://codeberg.org/keptn42/radiance-ktq) | Apache-2.0, gfx12 only | Refuses to load on gfx11. Read for sharing one input rotation across experts. |

Gufo's Flash-Next kernels stay approved for porting; its releases up to v0.46.0 do not mention Agnes.

| Agnes pack | Experts | How we could use it |
| --- | --- | --- |
| [Quat3rnion Loom](https://huggingface.co/Quat3rnion/Agnes-3.1-Pro-Halogen-Loom) (`87bc58b`) | Rotated INT4, 4.06 and 4.13 bpw | Runs on gfx1151 today in Halogen. 67.8 GB resident, 170 GB on disk. Same-host comparator and a check of our own rotated encoder. Reports 92.7% top-1 agreement with BF16 on prose, code and math. |
| [zephel01 GGUF](https://huggingface.co/zephel01/Agnes-3.1-Pro-GGUF) (`fa88bfe`) | Q4_K gate/up, IQ4_NL down | Closest published file to our first build, with Q8_0 dense layers, importance pooled over the repeated blocks, and the importance matrix. Calibration is mostly Japanese. Never run on AMD by its author. |
| [NikolaTuring GGUF](https://huggingface.co/NikolaTuring/Agnes-3.1-Pro-MI50-GGUF) (`552778c`) | IQ4_XS, with IQ4_NL down and selected layers | Run on three AMD MI50 cards. Keeps sparse-attention indexers in BF16. Separate Q8_0 and Q4_0 tables and an importance matrix from 51,200 tokens. |
| [FiskQ GGUF](https://huggingface.co/0xref/Agnes-3.1-Pro-FiskQ-GGUF) (`d08a90c`) | IQ4_XS gate/up, IQ4_NL down | Error-feedback rounding in stock GGUF types, 82.4 GB without a table. Shows how far rounding alone goes. |
| [d0p3 EXL3](https://huggingface.co/d0p3/Agnes-3.1-Pro-EXL3-z256-Basalt) (`1c92efc`) | EXL3 `mul1` at 3.0–4.0 bpw, 3.48 average | The only published Agnes EXL3 we found. Would save a conversion, but the experts sit in a `.basalt` container for a CUDA engine and need an extractor. |

**Shortcuts worth taking:** start importance weighting from a published matrix, then replace it with our own pooled statistics. zephel01's is already downloaded. Use one existing GGUF to bring up loading before our converter is finished. Other downloads are on request only.

## Choose the expert format

Every format with 128-value groups fits both expert widths, 640 and 2,560. K-quants do not fit 640, which is why down needs 6 bits in our first build. Sizes cover the 48 unique blocks. Read times are calculations at 232 GB/s, close to the [228–233 GB/s measured for two kernels](../benchmarks/experiments/2027-01-01-qwen4-check-bandwidth-PFWHnCjQYx23.md); they exclude trellis decoding, rotation and everything outside the experts.

| Experts | Average bpw | GiB | Reads per token | Runtime work |
| --- | ---: | ---: | ---: | --- |
| Q4_K + Q5_1 | 5.00 | 70.3 | 1.72 GB, 7.4 ms | None; tuned for Flash-Next |
| IQ4_XS + IQ4_NL | 4.33 | 60.9 | 1.49 GB, 6.4 ms | Routed-expert kernel for IQ4_NL |
| Rotated INT4 | 4.08 | 57.4 | 1.40 GB, 6.1 ms | New format; extend our [Hadamard staging](../hipengine/kernels/hip_gfx1151/ternary_g128.hip) |
| EXL3 or FITQ 2.0 | 4.00 | 56.2 | 1.38 GB, 5.9 ms | New format; see [trellis plan](reference/TRELLIS.md) |
| EXL3 or FITQ 2.0 | 3.50 | 49.2 | 1.20 GB, 5.2 ms | Same as above |

Keep Q4_K + Q5_1 for bring-up. A trellis format near 4 bpw is the first new format to consider and rotated INT4 the cheaper fallback. Of the two, EXL3 has kernels already tuned for Flash-Next, while FITQ 2.0 has [better published quality at equal size](reference/TRELLIS.md#what-others-have-measured), so test both. Either saves at most about 1.5 ms of expert reads per token, so the case rests on 14 GiB of memory or on better quality at equal size.

Decide before writing kernels: encode the same few blocks in all five formats from BF16, with error feedback for the GGUF types as well, and compare output error on real activations. Include a repeated block and rarely used experts. Port the better trellis format if 4.0 bpw matches or beats Q4_K + Q5_1, then confirm with the whole-model gates. Skip NVFP4 (about 4.5 bpw without hardware support here), KTQ at 5 bpw and hVQ at 5.6 bpw: none is smaller than the first build by enough to pay for a new format. Skip [STQ](reference/TRELLIS.md#stq-the-exl3-layout-with-other-codebooks) too: its two-weight codebook loses to EXL3 at 4 bpw, and we found no Agnes pack.

## Capacity worksheet

Use 120 GB = 111.76 GiB until the host reports a tighter usable limit. The [memory planner](../hipengine/loading/qwen4_exp_materialize.py) motivates these estimates; measure the actual serving allocation separately.

At 262,144 positions, KV bytes are `262144 × 14 × 2 (K,V) × 2 heads × (512 or 260 bytes)`. BF16 costs 7.00 GiB; INT8 with one FP32 scale per head costs 3.55 GiB. Add about 2.21 GiB for FP32 raw and pooled index keys, membership and selection, and 0.13 GiB for 42 recurrent blocks and history. Sparse selection does not truncate KV storage. Totals: **9.34 / 5.90 GiB** per sequence.

For gate/up and down bits per weight `g,d` including block overhead, routed bytes are `48 × 512 × 2560 × 640 × (2g+d) / 8`. Add 8 GiB assumed non-routed weights, 4 GiB scratch and 4 GiB reserve. No extra packed copies assumed.

| Gate/up + down | Unique experts GiB | Text BF16 KV GiB | Text INT8 KV GiB | Remaining with INT8 GiB |
| --- | ---: | ---: | ---: | ---: |
| Q4_K + IQ4_NL | 63.28 | 88.62 | 85.18 | 26.58 |
| Q4_K + Q5_1 | 70.31 | 95.65 | 92.21 | 19.55 |
| Q5_K + Q5_1 | 79.69 | 105.03 | 101.58 | 10.18 |
| Q4_K + Q8_0 | 82.03 | 107.37 | 103.93 | 7.83 |

Without sharing, Q4_K + Q5_1 experts cost 82.03 GiB. Measure before and after sharing. Charge vision weights and peak image workspace, draft weights/cache, verification and rollback, prefix snapshots, staging, alternate layouts and SSD page-cache pressure against remaining space. Count physical shared pages once. Record startup and steady-state peaks, available system memory, swap and GPU allocations. Replace estimates with measured simultaneous peaks before choosing Q5. Avoid retaining both raw and full tiled copies ([Flash-Next accounting](QWEN4EXP-T16-RESIDENCY.md)).

## Build and compare our GGUFs

1. On the gfx1151 host, check space for the source (~396 GB), outputs and temporary files. Pin revision `dee00f89ec797912d6edc350e737b75887aa23d1`, verify shard inventory and hashes, stream tensors by layer. Keep weights outside git. Record converter version, tensor map, seeds, calibration data split, hashes and byte counts. Preserve tokenizer, processor, source chat template and optional prediction weights. Emit separate trunk, interchangeable PLE, vision projector/tower and draft artifacts.
2. Start with Q4_K gate/up and Q5_1 down. Width 640 divides into 32-value blocks but not 256-value K blocks. Use Q8_0 for shared, delta and attention projections, preserve routers, norms and residual mixing in source or required higher precision. Compare IQ4_NL vs Q8_0 embedding and Q6_K vs Q8_0 output. Keep the first vision reference BF16.
3. Compare plain rounding, importance weighting and pooled error feedback on the same source. Collect per-expert input statistics over chat, code, tools, multilingual documents, long contexts and image-conditioned prompts. Record expert coverage and rare-expert fallback. Pool all logical passes before encoding each tied matrix once. Hold evaluation prompts out. Test selective Q8_0 down upgrades by measured sensitivity, then Q5_K gate/up. Change one family at a time.
4. Compare grouped prefill and single-request decode. Logical expert reads per token are `56 × 10 × 2560 × 640 × (2g+d) / 8`: 1.72 GB for Q4_K/Q5_1 versus 1.55 GB for uniform 4.5-bit weights. This excludes dense traffic and attention. Check scale/layout conversion and actual [gfx1151 kernels](../hipengine/kernels/hip_gfx1151/__init__.py) before ranking NVFP4. A smaller file need not decode faster.

## PLE experiment: change only the n-gram table

Agnes uses Flash-Next's table: 31 source shards (99.2 of 102.4 GB) have the same published SHA-256 in both repositories, and Baekpica reports that all 128 table tensors match. Table results therefore apply to both models.

Freeze trunk, tokenizer, hash function, KV precision, prompt token IDs, chunking, scheduling and sampling. Disable drafting for isolation. Generate every table directly from BF16. Check reader support for 160-wide rows and scales; add a tested decoder if needed rather than silently expanding the table in memory.

| Table | Approximate disk GB | Logical bytes/token (16 rows) |
| --- | ---: | ---: |
| BF16 reference | 102.4 | 5,120 |
| Lossless block compression | measure | codec-dependent; decoded bytes must match BF16 |
| E4M3 FP8, global scale | 51.2 plus scale | 2,560 |
| Q8_0 | 54.4 | 2,720 |
| IQ4_NL | 28.8 | 1,440 |

- **Correctness:** replay identical row IDs, including repeats, rare rows and page boundaries. Check exact BF16 recovery for lossless formats. For lossy formats log row error, post-PLE residual error and held-out gold-text negative log-likelihood deltas against the same trunk with BF16 PLE. Score task outcomes, including names, numbers, code identifiers, multilingual text and long retrieval. Separate trunk loss from table loss.
- **Speed:** repeat paired cold and warm runs at short, 32K, 128K and near-256K lengths. Document and verify cache state. Measure physical reads, page faults, unique rows/pages, CPU decode and staging stalls, first-token latency, prompt throughput, decode latency distribution and memory peaks. Sixteen separate 4 KiB reads per token would touch 16 GiB over 256K before reuse or straddling. Logical bytes alone cannot predict SSD time.
- **Decision:** compare mmap first, then isolate row coalescing, chunk prefetch and direct reads on finalists. Report variation and quality by workload. Prefer the fastest quality-preserving option within budget; retain BF16 if compression buys no useful time or capacity. Retest the winner with the final KV, vision and draft combination.

## Compare both DFlash2 drafters

Test the original [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) against [Dyluhn/Agnes-3.1-Pro-DFlash2](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2) on the same Agnes target. To isolate the effect of fine-tuning, keep incoai's weights unchanged but remap its [48-layer taps](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/blob/main/config.json) `[5, 15, 25, 35, 45]` to the Agnes mapping below. Use Dyluhn's standalone weights, not the Radiance pack. Budget 1.12 GiB for the standalone BF16 weights before cache and workspace. Agnes ships no MTP tensors: its config declares a layer, but the source tensor index (1,819 tensors) has none.

For both drafters, follow the [Agnes tap convention](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2/blob/main/config.json): take the unweighted mean of all four residual streams at logical layers `[5, 15, 33, 43, 53]` of 56, even when weights are shared. Block size 8 allows up to seven proposals. The drafter supports 262,144 positions but attends over only 2,048 tokens. Measure acceptance and wall time separately on long-document questions that depend on earlier context.

## Execution checklist

- [ ] Verify source and geometry, and capture reference tensors and outputs from the original BF16 model.
- [ ] Validate text generation with BF16 KV, then sharing, calibration and PLE variants. Check both sides of the sparse attention transition and unrelated lengths. Verify long retrieval at early, middle and late positions and continued generation near capacity with both KV policies.
- [ ] Check image preprocessing, patch positions, projected embeddings, OCR, document questions and multi-turn image history against the original processor and reference outputs.
- [ ] Compare ordinary generation and both DFlash2 drafters on identical prompts and sampling settings. Report paired gains and regressions by workload and context length, not just the overall mean. Verify logical layer taps and four-stream pooling, rejection rollback and image-conditioned continuation. Record accepted tokens per verification, draft prefill, verifier time and total wall time. Do not assume Flash-Next draft compatibility.
- [ ] Run the joint acceptance case above, including repeated requests and cleanup. Confirm actual backend, selected kernels, context, draft participation and fallback reasons. If over budget, remove duplicate storage first, then compare smaller draft and weight choices; report any reduced scope explicitly.
- [ ] Apply [operator and combined model gates](EXECUTION-PROFILES.md#4-the-production-quality-gate), [model evaluation](reference/MODEL-EVALS.md) and [benchmark rules](BENCHMARK.md). Record commands, host, artifact manifests, task denominators, failures and paired timings in [experiments](../benchmarks/experiments/README.md). Compare against the best working same-host engine on equal workloads. Publish a model card only for demonstrated capabilities.
