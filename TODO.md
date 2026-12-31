# TODO

Live punchlist. Per-model status lives in `docs/model-cards/`; campaigns in `docs/campaigns/`.

## Top priority

1. [ ] **inference-optimization pass on gfx1100** — work through https://github.com/lhl/inference-optimization against hipEngine on gfx1100; evaluate/land applicable techniques.
2. [ ] **SoloSpec implementation** — Glimmer 1.5 (Muse Glimmer) speculative decoding with a small (~250 MB) FP16 LoRA adapter instead of a full draft model. Reference: llama.cpp PR [#35316](https://github.com/ggml-org/llama.cpp/pull/35316) (draft), LoRA [JohnUser/glimmer-solo-lora-gguf](https://huggingface.co/JohnUser/glimmer-solo-lora-gguf), paper https://nvlabs.github.io/SoloSpec/. PR reports ~+60% decode (53.5 → 85.8 tok/s aggregate, best depth 4-5) at 224 MiB vs 2,822 MiB for DFlash2 Q8.

## After the 2026 year-end release

From the Qwen4 and drafting work of December 2026, on gfx1151. Gains are projections from kernel traces unless marked as measured.

- [ ] **First token under load: the rest of the gap** — Qwen4-35B with drafts at 8 requests: edits 0.85 s against Gufo's 0.58, code 0.30 against 0.15 (measured). What is left is the pass that runs when a request arrives (0.32 s for edits), its own prompt (0.37 s) and others' prompts (0.17 s). Measure mixed, tool and agent-session traffic before more scheduling work: reading several prompts per turn brought [nothing](benchmarks/experiments/2026-12-31-qwen4-several-prompts-per-turn-zopxrP2350Nz.md).
- [ ] **Qwen4 prompts: router and mixers** — about 9 and 12 ms of an 852-token prompt behind Gufo's `DenseF16GEMMKernel<64, 64>` + `RouterTopKKernel` and `W8A8BlockedWmmaGEMMKernel` + `HcCombine*`.
- [ ] **Shorter DFlash2 blocks** — run a block with as many positions as drafts are wanted. Expected: 1% for one request, 3–4% at 4 to 8.
- [ ] **Q4_K drafter products** — of 8 to 32 rows, in place of BF16, Q8_0 and the Q4_K tiles for many rows. A DFlash2 pass for four requests takes 5.9 ms and Gufo's 2.4, of a round of 65 (measured), so about 5% for code at 4 requests. See Gufo's `d2::k_gemv_q4k` and [where our time goes](benchmarks/results/2026-12-31-qwen4-35b-gufo-matrix/README.md).
- [ ] **Target checks of 16 to 24 rows** — 49 and 61 ms against about 43 to 47 in Gufo for 17 rows, the largest part of the gap for code at 4 requests (measured).
- [ ] **Resumed prefixes without draft rows** — a drafting request that resumes from the prefix of a plain one lacks its draft rows. Find out what alternating sessions lose. And an exact repeat of a prompt is read again when it drafts, on Qwen4 1.24 s against 0.28 s without drafts at 3,074 tokens (measured): keep the first token and what the drafter needs with the stored prompt.
- [ ] **Sampled requests side by side** — choose between sampling per row on the GPU and the shared shortlist.
- [ ] **One drafting rule for all models** — one adaptive rule and a choice of drafter per request, instead of defaults per model. See [DRAFTING.md](docs/reference/DRAFTING.md).
- [ ] **Comparison matrix** — add Loom, llama.cpp, 16 requests and sampling to the [Qwen4-35B matrix](benchmarks/results/2026-12-31-qwen4-35b-gufo-matrix/README.md), and coding-agent sessions beside Gufo.
- [ ] **Visual benchmark** — one for all models that read images, with drafts on and off. So far only drawings, rendered text and a drawn web page were checked. Screenshots (text, layout, controls), dense documents (character and word errors), Japanese and other scripts, tables (cells, rows, valid JSON), charts, photographs, several images (which is which), small text and unusual shapes. For Gemma 4, whether larger budgets than the default of 280 tokens per image read documents better.
- [ ] **Images: what is missing** — the first image loads the encoder, which takes 23 s on NemoChonk Flash, 6 on Nano and 1 on Qwen4-35B (measured); load it at the start if there is room. Muse Glimmer's encoder takes about 4 to 10 s per image, and its `logprobs` end in a 500. Inkling 2 Mini's GGUF takes no images. Flash-Next's images need a check with its own vision file. Two requests with new full HD images at once are encoded one after the other: four take 2.1 to 7.8 s to their first tokens, beside four texts.
- [ ] **GPU idle gaps** — how often a pass finds its recording, and the idle time between launches where it does not.
- [ ] **Review backlog of 2026-12-30** — long concurrent 27B prompts; PARO checks deeper than four rows.

## After v0.13.0

- [ ] **Laguna S 2.1 pass** — load the current [`Q4_K_M`](https://huggingface.co/poolside/Laguna-S-2.1-GGUF) first. Poolside replaced the file on 2026-07-27 and the loader accepts only the older upload (`e08e1fe855`): 267 tensors have types it refuses, Q8_0 in attention, shared experts, embedding and head, and BF16 in the experts of eight layers. Then measure and tune the new file. See [LAGUNA.md](docs/campaigns/LAGUNA.md).
- [ ] **Maple-Preview pass** — long prompts and decode on gfx1151. Prompts run at 753 tok/s at 512 tokens, 102 at 1,024 and 62 at 4,096; rows past the 512-token sliding window run one at a time. Decode is 153.8 tok/s after short prompts and 51.2 after 512 tokens. Deepgrove sped up its own MLX decode on 2026-09-17, worth reading first. See [MAPLE.md](docs/campaigns/MAPLE.md).
- [ ] **Long prompts in the quality gate** — decide whether `quality-gate-long-history-v1.jsonl` joins the default run. Without it the gate hardly tests prompt kernels that start at 128 tokens or more: with and without Loom, 46 of 52 Qwen4 texts scored exactly the same. It doubles the run time.
- [ ] **NemoChonk Nano's loss in Japanese** — production is 0.011 ± 0.007 nats/token worse than `strict` on the quality gate's Japanese texts. Small, within the limit of 0.02, but more than rounding. Find which FP16 or fused route causes it. See [MODEL-NEMOCHONK.md](docs/model-cards/MODEL-NEMOCHONK.md).

## v0.12.1 follow-up

- [ ] **Gemma 4 batched results differ from one-at-a-time** — `assistant_forward`, `mtp_batch_parity` and `packed_batch_forward[53-0-3]` GPU tests; in one case MTP rejects drafts that single-step decoding accepts. Also fails on v0.11.0. The NaN in `packed_batch_forward[53-0-3]` comes from the tiny test model: every prompt of 32 tokens or more gives NaN there, probably FP16 overflow on its random weights. The real 26B model gave finite logits on 353 prompts of 6 to 432 tokens (2026-12-27).
- [ ] **Scaled BF16→FP16 cast returns wrong values** — `bf16_to_fp16_scaled_rows_kernel` in `hipengine/kernels/hip_gfx1100/convert/cast.hip`; threads other than 0 may read `row_scales` before the write lands. Only the opt-in Laguna `hipblaslt_scaled` mode uses it.
- [ ] **gfx1151 stall guard remaps healthy waits** — any wait over 2 s is remapped every 2 s, including a 6 s prefill on a bare session. Decide on the wait length or a progress check; shortening it makes this worse.
- [ ] **gfx1151 stall reports** — rerun the single-file reproducer for longer on the Framework Desktop (0 stalls in 1,099 bursts over 60 s) and add the result to the upstream issue #10959.
- [ ] **One-off hang on exit** — seen once; cause unknown.
- [ ] **Bare-session bulk prefill is slow** — about 1,000 tokens in 28 s, against 2 s through `LLM.generate()`.
- [ ] **Verifier bulk mode raises `TypeError` at position 1,024** — the AOTriton call in `qwen35_gguf_verify_single_layer_stack.py` omits the rotary tables. Direct callers only; serving and `LLM` MTP pick another route.
- [ ] **Q6_K GEMV tolerance** — `test_gpu_gguf_k_gemv` fixed-vocab cases for 2 to 8 rows exceed 1e-4 on one to three values, by up to 1.7e-4 on values near 7.
- [ ] **Mixed decode group test is timing sensitive** — the overlap check in `tests/test_live_gguf_mixed_decode_groups.py` can fail when the first request finishes early.
- [ ] **GPU tier leaks state between tests** — five tests fail in a shared process and pass alone.
- [ ] **Retest on gfx1100** — v0.12.0 ran on gfx1151 only; include the 24 GB capacity gate.
- [ ] **Live tests that need missing models** — PARO, DMS serving, the 35B Q3 cases, Qwen3.8-27B UD, Gemma 4 MTP GGUF.
- [ ] **SoloSpec entry above** — `origin/solospec` says the campaign closed with a negative width sweep; confirm and remove it.

## Models

- [ ] **MinerU 2.5** — Qwen2-VL contract: vision tower + decoder, layout → crops → recognition. See [MODEL-MINERU.md](docs/model-cards/MODEL-MINERU.md).
- [ ] **PaddleOCR-VL** — ERNIE decoder + NaViT variable-resolution patching/packing.
- [ ] **GLM-OCR** — CogViT tower, downsampling connector, four-norm GLM decoder; resolve rotary discrepancy before GGUF oracle. See [MODEL-GLM-OCR.md](docs/model-cards/MODEL-GLM-OCR.md).
- [ ] **Qwen-Image-2.1** — flow-match DiT sampling + VAE decode (new capability class).
- [ ] **shisa-asr-v0.95b** — Phi4MM audio front end.
- [ ] **Gemma 3 multimodal** — MedGemma 1.5, TranslateGemma (template fix for lang-code params).
- [ ] **Embeddings** — bge-m3 / Qwen3-Embedding-8B encoder-pooling path (no embeddings route exists today).

## Open qualification / campaigns

- [ ] **Inkling 2 Mini DFlash2 draft acceptance** — check `hipengine/loading/dflash.py` and `hipengine/speculative/dflash2_*` against the four llama.cpp#33073 requirements (embedding RMS-norm, visit-based `target_layer_ids`, softcap order, unpadded vocab selector). See [INKLING2-MINI-GGUF-EXECUTION.md](docs/campaigns/INKLING2-MINI-GGUF-EXECUTION.md).
- [ ] **VibeVoice-ASR** — production qualification (gfx1100 unverified, quality/listening gates). See [MODEL-VIBEVOICE-ASR.md](docs/model-cards/MODEL-VIBEVOICE-ASR.md).
- [ ] **VibeVoice TTS** — remaining qualification (held-out voices, Chinese, long turns, batching). See [MODEL-VIBEVOICE-TTS.md](docs/model-cards/MODEL-VIBEVOICE-TTS.md).
- [ ] **Prefix caching** — agentic transcript-replay + closed-loop A/B matrix (AR/MTP × cache off/on) under [AGENTIC-OPT.md](docs/campaigns/AGENTIC-OPT.md); radix is default.
- [ ] **Qwen3.8-Flash-Next serving follow-up** — in progress. See [QWEN38FN-SERVING-FOLLOWUP.md](docs/campaigns/QWEN38FN-SERVING-FOLLOWUP.md).

## Machines

- **gfx1100**: TP=2 support (planned, unimplemented). See [QWEN38-27B-GFX1100-TP2.md](docs/campaigns/QWEN38-27B-GFX1100-TP2.md).
- **gfx1151**: prefix caching testing.
- **zbook**: new model implementations.
