# TODO

Live punchlist. Per-model status lives in `docs/model-cards/`; campaigns in `docs/campaigns/`.

## Top priority

1. [ ] **inference-optimization pass on gfx1100** — work through https://github.com/lhl/inference-optimization against hipEngine on gfx1100; evaluate/land applicable techniques.

## Independent campaigns for v0.15.0

Long pieces of work that need no other one, mostly on the zbook (gfx1151), in this order. Each has its own
branch and worktree, its own measurements and its own end. Only one of them uses a machine's GPU at a time.

1. [ ] **Glimmer SoloSpec** (`glimmer-solospec`) — runs in the `fast` profile through `LLM` and the server. On gfx1151 it makes 27.7 tok/s against 12.7 plain and 46.8 with DFlash2, in 1.5 GiB less memory than DFlash2. See the [model card](docs/model-cards/MODEL-MUSE-GLIMMER-1.5.md#solospec-drafting-without-a-draft-model).
   - Sampled requests are the exception: 27.4 tok/s against 21.3, since DFlash2 checks sampled drafts exactly even in `fast`. INT8 checks for sampled DFlash2 drafts may be the larger win; that needs a quality comparison first.
   - Left: decide whether to merge it as the low-memory option, and measure it on gfx1100, where `production` has the INT8 verifier too.
   - Only an adapter that drafts better can close the gap to DFlash2. Tuning this one cannot.
2. [ ] **Maple long context** (`maple-optimization`) — long prompts and decode on gfx1151. Prompts run at 753 tok/s at 512 tokens, 102 at 1,024 and 62 at 4,096; rows past the 512-token sliding window run one at a time. Decode is 153.8 tok/s after short prompts and 51.2 after 512 tokens. Deepgrove sped up its own MLX decode on 2026-09-17, worth reading first. See [MAPLE.md](docs/campaigns/MAPLE.md).
   - First: decide on the branch's two unmerged decode commits (`86500d2bb`, `d9f00efaa`).
   - Then: prefill whole blocks past the sliding window, long-context decode, expert dispatch.
   - Done when: 1,024 to 16K prompts hold most of the 512-token speed, and the quality gate passes at 16K.
3. [ ] **Laguna S 2.1, current file** — load the current [`Q4_K_M`](https://huggingface.co/poolside/Laguna-S-2.1-GGUF) first. Poolside replaced the file on 2026-07-27 and the loader accepts only the older upload (`e08e1fe855`): 267 tensors have types it refuses, Q8_0 in attention, shared experts, embedding and head, and BF16 in the experts of eight layers. Then measure and tune the new file. See [LAGUNA.md](docs/campaigns/LAGUNA.md).
   - Done when: old and new files both load, the new one matches llama.cpp's answers, and prefill, decode and DFlash have been tuned on it.
4. [ ] **Prefix cache in agentic use** — replay transcripts and run closed-loop coding tasks with the cache off and on, plain and with MTP. Radix is the default. The tasks and earlier results are in [AGENTIC-OPT.md](docs/campaigns/AGENTIC-OPT.md), which is closed.
   - Measure: time per task, time to first token on later turns, reused and recomputed tokens, peak memory, evictions, right tool calls, draft acceptance after a restore.
   - Done when: the matrix is filled in and its largest loss is fixed or explained.
5. [ ] **Qwen4-35B prompts under 257 tokens** — on gfx1151 a prompt of 192 tokens takes 0.37 s and one of 384 takes 0.23 s. The wide routes seem to start at 257 rows; find which steps stay on the slow ones. Likely helps short follow-up turns.
   - Done when: no shorter prompt takes longer than a 384-token one.
6. [ ] **Longer quality runs** — more texts, longer contexts and more model families, overnight. Includes a decision: whether `quality-gate-long-history-v1.jsonl` joins the default run. Without it the gate hardly tests prompt kernels that start at 128 tokens or more: with and without Loom, 46 of 52 Qwen4 texts scored exactly the same. It doubles the run time.

## After v0.13.0

- [ ] **NemoChonk Nano's loss in Japanese** — production is 0.011 ± 0.007 nats/token worse than `strict` on the quality gate's Japanese texts. Small, within the limit of 0.02, but more than rounding. Find which FP16 or fused route causes it. See [MODEL-NEMOCHONK.md](docs/model-cards/MODEL-NEMOCHONK.md).

## v0.12.1 follow-up

- [ ] **gfx1151 stall guard remaps healthy waits** — any wait over 2 s is remapped every 2 s, including a 6 s prefill on a bare session. Decide on the wait length or a progress check; shortening it makes this worse.
- [ ] **gfx1151 stall reports** — rerun the single-file reproducer for longer on the Framework Desktop (0 stalls in 1,099 bursts over 60 s) and add the result to the upstream issue #10959.
- [ ] **Bare-session bulk prefill is slow** — about 1,000 tokens in 28 s, against 2 s through `LLM.generate()`.
- [ ] **Mixed decode group test is timing sensitive** — the overlap check in `tests/test_live_gguf_mixed_decode_groups.py` can fail when the first request finishes early.
- [ ] **GPU tier leaks state between tests** — five tests fail in a shared process and pass alone.
- [ ] **Retest on gfx1100** — v0.12.0 ran on gfx1151 only; include the 24 GB capacity gate.
- [ ] **Live tests that need missing models** — PARO, DMS serving, the 35B Q3 cases, Qwen3.8-27B UD, Gemma 4 MTP GGUF.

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
- [ ] **Qwen3.8-Flash-Next serving follow-up** — in progress. See [QWEN38FN-SERVING-FOLLOWUP.md](docs/campaigns/QWEN38FN-SERVING-FOLLOWUP.md).

## Machines

- **gfx1100**: TP=2 support (planned, unimplemented). See [QWEN38-27B-GFX1100-TP2.md](docs/campaigns/QWEN38-27B-GFX1100-TP2.md).
- **gfx1151**: prefix caching testing.
- **zbook**: new model implementations.
