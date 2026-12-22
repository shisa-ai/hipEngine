# TODO

Live punchlist. Per-model status lives in `docs/model-cards/`; campaigns in `docs/campaigns/`.

## Top priority

1. [ ] **Benchmark data + freshness system** — keep README / `benchmarks/README.md` benchmark tables current, representative, and regenerated from structured data. Initial registry, freshness CLI and generated tables landed; remaining work is refresh planning, execution provenance, and migrating legacy tables.
   - Store published numbers as structured data (JSON per sweep/table: model, quant, workload, context, concurrency, KV policy, profile, host, date, commit, artifact) and generate the README tables dynamically from it instead of hand-edited rows.
   - Add a caption/bullet under each table with the model/testing details (what ran, workload shape, date, commit) so rows are interpretable without the full report.
   - Track last sweep per benchmark (including concurrency, prefix caching, coding-agent replay) and detect code edits that affect published numbers; flag refresh only when affected. Build on `scripts/sync_benchmark_readme.py` and `scripts/run_*_readme_refresh.sh`.
   - Rework the other benchmarks (concurrency, prefix caching, etc.) so they are representative rather than merely old; they don't need to be re-run on every change.
2. [ ] **inference-optimization pass on gfx1100** — work through https://github.com/lhl/inference-optimization against hipEngine on gfx1100; evaluate/land applicable techniques.
3. [ ] **SoloSpec implementation** — Glimmer 1.5 (Muse Glimmer) speculative decoding with a small (~250 MB) FP16 LoRA adapter instead of a full draft model. Reference: llama.cpp PR [#35316](https://github.com/ggml-org/llama.cpp/pull/35316) (draft), LoRA [JohnUser/glimmer-solo-lora-gguf](https://huggingface.co/JohnUser/glimmer-solo-lora-gguf), paper https://nvlabs.github.io/SoloSpec/. PR reports ~+60% decode (53.5 → 85.8 tok/s aggregate, best depth 4-5) at 224 MiB vs 2,822 MiB for DFlash2 Q8.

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
