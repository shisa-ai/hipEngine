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

Technique reference only: we build our own GGUFs and do not download or run these, and llama.cpp is not a control for this campaign (lead decision, 2027-01-02). These are publisher descriptions, not comparable benchmarks. Disk totals, trunk sizes and device residency are different quantities.

| Conversion | Technique worth testing | Role here |
| --- | --- | --- |
| [Me-Daniel GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF) | 67.4 GB trunk: IQ3_XXS gate/up with IQ4_XS edges, IQ4_NL down and separate 28.8 GB IQ4_NL table. 46.5 GB variant uses importance-weighted Q2_0 down, IQ2_S/IQ1_S gate/up and late down scaling. Joint rounding across passes may break sharing. | Mixed low-bit gate/up layouts, if memory forces us below Q4_K. |
| [sojufx NVFP4](https://huggingface.co/sojufx/Agnes-3.1-Pro-NVFP4) | Group-16 experts with matched gate/up outer scales, MXFP8 projections/shared/head, BF16 sensitive tensors, global-scale E4M3 table. Reports 129.1 GiB disk and 69.4 GiB resident after sharing. | First NVFP4 alternative. Study loop sharing and Agnes DFlash2; Spark throughput does not predict Radeon speed. |
| [timbuksu FLARE](https://huggingface.co/timbuksu/Agnes-3.1-Pro-NVFP4-FLARE-src) | Pools activation statistics across all three uses for Hessian-based GPTQ, block-16 ordering, quadratic scale search and aligned fused scales. Reports 11.27 GiB saved by sharing. | Adapt pooled calibration to GGUF; verify equal outputs of the encoder for tied weights. |
| [sakamakismile NVFP4](https://huggingface.co/sakamakismile/Agnes-3.1-Pro-NVFP4) | Expert-only W4A16, E4M3 block scales and FP32 projection scales. 193.68 GB including original 102.4 GB BF16 table. | Isolate expert loss. Do not copy the pinned-host-table deployment on unified memory. |
| [d0p3 Basalt](https://huggingface.co/d0p3/Agnes-3.1-Pro-NVFP4-Basalt) | 110 GiB pack, NVFP4 experts, Q6_K dense with Q8_0 for incompatible rows, IQ4_NL direct SSD reads, learned expert profile, vision and remapped DFlash2 taps. | Compare direct reads and tap mapping; no need to adopt Basalt's container or expert offload. |
| [Dyluhn KTQ Radiance](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-KTQ-5.0bpw-radiance) | K5 MAD codebook, lossless `ktq_eblock` BF16 table (95.37 to 68.01 GiB), four-stream mean taps and shared output reranking. 159.76 GiB container. | Lossless random-access control and draft design; patched dual gfx1201 deployment differs from ours. |
| [Baekpica hVQ](https://huggingface.co/Baekpica/Agnes-3.1-Pro-VQ-GGUF) | 5.625 bits/weight, sign-split four-weight code with residual book and Hessian error feedback, unique blocks, Q8_0 body, FP8 table. Reports 1.011 perplexity ratio on 53,261 held-out tokens. | Quality comparator; codebook kernels would need their own speed evidence. |
| [0xref FiskQ](https://huggingface.co/0xref/Agnes-3.1-Pro-FiskQ-GGUF) | Hessian rounding, scale/code search, SwiGLU equalization and end-to-end KL recovery. NearLossless proposes IQ4_XS/IQ4_NL, Q8_0 dense, Q6_K head and lossless BF16 table; lower tiers reduce gate/up bits. | Treat the 77.1 GiB trunk as an estimate pending [file verification](https://huggingface.co/0xref/Agnes-3.1-Pro-FiskQ-GGUF/tree/main), not an available baseline. |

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

Test the original [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) against [Dyluhn/Agnes-3.1-Pro-DFlash2](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2) on the same Agnes target. To isolate the effect of fine-tuning, keep incoai's weights unchanged but remap its [48-layer taps](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/blob/main/config.json) `[5, 15, 25, 35, 45]` to the Agnes mapping below. Use Dyluhn's standalone weights, not the Radiance pack. Budget 1.12 GiB for the standalone BF16 weights before cache and workspace. The author also reports no native MTP tensors in Agnes; check the source tensor index rather than relying on its config.

For both drafters, follow the [Agnes tap convention](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2/blob/main/config.json): take the unweighted mean of all four residual streams at logical layers `[5, 15, 33, 43, 53]` of 56, even when weights are shared. Block size 8 allows up to seven proposals. The drafter supports 262,144 positions but attends over only 2,048 tokens. Measure acceptance and wall time separately on long-document questions that depend on earlier context.

## Execution checklist

- [ ] Verify source and geometry, and capture reference tensors and outputs from the original BF16 model.
- [ ] Validate text generation with BF16 KV, then sharing, calibration and PLE variants. Check both sides of the sparse attention transition and unrelated lengths. Verify long retrieval at early, middle and late positions and continued generation near capacity with both KV policies.
- [ ] Check image preprocessing, patch positions, projected embeddings, OCR, document questions and multi-turn image history against the original processor and reference outputs.
- [ ] Compare ordinary generation, native MTP if present and both DFlash2 drafters on identical prompts and sampling settings. Report paired gains and regressions by workload and context length, not just the overall mean. Verify logical layer taps and four-stream pooling, rejection rollback and image-conditioned continuation. Record accepted tokens per verification, draft prefill, verifier time and total wall time. Do not assume Flash-Next draft compatibility.
- [ ] Run the joint acceptance case above, including repeated requests and cleanup. Confirm actual backend, selected kernels, context, draft participation and fallback reasons. If over budget, remove duplicate storage first, then compare smaller draft and weight choices; report any reduced scope explicitly.
- [ ] Apply [operator and combined model gates](EXECUTION-PROFILES.md#4-the-production-quality-gate), [model evaluation](reference/MODEL-EVALS.md) and [benchmark rules](BENCHMARK.md). Record commands, host, artifact manifests, task denominators, failures and paired timings in [experiments](../benchmarks/experiments/README.md). Compare against the best working same-host engine on equal workloads. Publish a model card only for demonstrated capabilities.
