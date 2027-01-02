# TODO

Live punchlist. Per-model status lives in `docs/model-cards/`; campaigns in `docs/campaigns/`.

## Resume here

- [ ] **Qwen3.6-35B: faster Q8 decode** (`UD-Q3_K_M`, `UD-Q4_K_M`, `UD-Q4_K_S`; the plain `Q4_K_M` has no dense Q8) — send the single-row BF16 products to `gguf_q8_0_wave_rows`. Estimate: 0.39 ms per token, 3 to 4% at 93 tok/s. Not measured with the model.
  - Why: the kernel rejected in July 2026 was 34 to 55% faster only with its weights in the 96 MB cache. From VRAM, as in decode, it gains 6 to 14% on the large matrices, and `wave_rows`, which we have, gets almost all of that with the same error ([measurements](benchmarks/experiments/2027-01-01-q8-decode-from-vram-0Pu9ez0JdqPB.md), [ROOFLINE 12.13](docs/ROOFLINE.md)).
  - First: register `wave_rows_bf16_bf16` for `hip_gfx1100` (today only `hip_gfx1151` has it) and select it in `_pack8_decode_dispatch` for one row and a multiple of 256 inputs, in `fast`. Pairs that share a launch (`ffn_gate_shexp` with `ffn_up_shexp`, `attn_k` with `attn_v`) need a comparison of their own.
  - Profile again at the same time: in July, 2.5 of 11.3 ms per token lay outside the kernels, with 671 launches. That may be the larger gain.
  - Done when: alternating runs on the W7900 show the gain, the quality gate passes, and the route is the production default. Look at the logits that moved by up to 3.9 in July; all three kernels are equally far from float64, so rounding is the likely cause.
  - Time kernels on more matrices than the cache holds (768 MiB here), or the result is that of the cache.
  - On gfx1151 this landed with `hipengine/runtime/gguf_q8_raw.py`, for one to eight rows and for prompts, pairs and triples included: decode 16.04 to 15.16 ms per token. A backend asks for it with `GGUF_DENSE_Q8_0_RAW` and the registered kernels, so gfx1100 may need little more than those and its own measurements.

## Top priority

1. [ ] **inference-optimization pass on gfx1100** — work through https://github.com/lhl/inference-optimization against hipEngine on gfx1100; evaluate/land applicable techniques.

## Independent campaigns for v0.15.0

Long pieces of work that need no other one, mostly on the zbook (gfx1151), in this order. Each has its own
branch and worktree, its own measurements and its own end. Only one of them uses a machine's GPU at a time.

1. [ ] **Glimmer SoloSpec on gfx1100** — it runs wherever a profile has the INT8 verifier and is the low-memory option on gfx1151: 27.7 tok/s against 46.8 with DFlash2, in 1.5 GiB less memory. See the [model card](docs/model-cards/MODEL-MUSE-GLIMMER-1.5.md#solospec-drafting-without-a-draft-model).
   - Left: measure it on gfx1100. Only an adapter that drafts better can close the gap to DFlash2; tuning this one cannot.
   - Done when: the model card has gfx1100 rates and memory beside those of DFlash2.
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
- [ ] **Release rates of Laguna and Maple on gfx1151** — left out of the refresh of 2026-12-31, so their published rates are those of v0.13.0. Laguna has read drafted prompts and long histories in new ways since. `ONLY="laguna|maple"` with the scripts of that refresh, about 35 minutes.
- [ ] **NemoChonk Nano drafts cost about 0.5 ms more each than in v0.13.0 on gfx1151** — the 24-token bench fell from 70.7 to 68.2 tok/s with the same drafts accepted, in two runs; plain decoding is unchanged. Look at what changed in `hipengine/generation/nemochonk.py` since `f38178a37`, first at the shared drafting loop (`9490b95e9`) and the probabilities it reads. [Data](benchmarks/results/2026-12-31-gfx1151-mtp/README.md).
- [ ] **Visual benchmark** — one for all models that read images, with drafts on and off. So far only drawings, rendered text and a drawn web page were checked. Screenshots (text, layout, controls), dense documents (character and word errors), Japanese and other scripts, tables (cells, rows, valid JSON), charts, photographs, several images (which is which), small text and unusual shapes. For Gemma 4, whether larger budgets than the default of 280 tokens per image read documents better.
- [ ] **Images: what is missing** — the first image loads the encoder, which takes 23 s on NemoChonk Flash, 6 on Nano and 1 on Qwen4-35B (measured); load it at the start if there is room. Muse Glimmer's encoder takes about 4 to 10 s per image, and its `logprobs` end in a 500. Inkling 2 Mini's GGUF takes no images. Flash-Next's images need a check with its own vision file. Two requests with new full HD images at once are encoded one after the other: four take 2.1 to 7.8 s to their first tokens, beside four texts.
- [ ] **GPU idle gaps** — how often a pass finds its recording, and the idle time between launches where it does not.
- [ ] **Review backlog of 2026-12-30** — long concurrent 27B prompts; PARO checks deeper than four rows.

### Several requests in one pass, January 2027

Inkling 2, Hy4.1 and Muse Glimmer serve several requests since 2027-01-02 ([lessons](docs/reference/TUNING-gfx1151.md#carried-over-to-other-models)).

- [ ] **Prompts of several requests in one pass** — the largest gap to llama.cpp at four requests on [the same files](benchmarks/experiments/2027-01-01-engines-same-files-aDbpVXHpVTS0.md): with four code prompts of 180 tokens its first tokens come after 0.20 s on Gemma 4, 0.45 on Inkling 2 and 0.80 on Glimmer, ours after 0.56, 1.02 and 1.77 (measured, single runs). Qwen4 already reads several prompts per turn.
- [ ] **Inkling 2: one request and four** — Gufo needs 19.2 ms per token against our 21.6 and 0.13 s for a short prompt against 0.28. At four rows llama.cpp needs about 42 ms per pass and we 54: 6 ms are gaps between 2,035 launches and 6.5 ms kernels that run once per request (trace). Merge those over the rows, then record the pass.
- [ ] **Gemma 4: four requests without drafts** — 127 tok/s while all answer, against 136 (HIP) and 148 (Vulkan) in llama.cpp (measured, single runs). Trace a pass of four rows first.
- [ ] **On the W7900** — [Inkling 2](benchmarks/experiments/2027-01-01-inkling2-shared-rows-8z5aqmA25eOh.md) and [Glimmer](benchmarks/experiments/2027-01-01-glimmer-shared-checks-tloiKQfzYuXR.md) share passes there by the same code, untimed. Check the bits alone and in company, then 1, 2, 4 and 8 requests through `hipengine serve`. Two rows may be slower than two passes there: `_TILE_ROWS` and `SHARED_DECODE_ROWS` are gfx1151 numbers.
- [ ] **Glimmer reads one prompt at a time** — with four requests of 4,000 tokens the last one waits 28 s for its first token (measured). Prompts of several requests could share a chunk, or take turns in smaller pieces.
- [ ] **Hy4.1: drafts in shared steps** — from three requests on it decodes without drafts. A check of eight rows takes 122 ms and a step of four 94 (measured), so two requests with four rows each are the case to try first.
- [ ] **Hy4.1 ignores `"speculative_mtp": false`** — its session drafts by itself, and the field only reaches models that declare an MTP route. Give its plugin a serving declaration like Gemma 4's and let `open_frame(drafts=)` choose.
- [ ] **Hy4.1's host session and the dense Llama path** still serve one request at a time.

### Left from the live tests of 2027-01-02, gfx1151

All 605 GPU kernel files and 208 live files ran. What is open:

- [ ] **Qwen3.6: a check of eight rows picks other words than single steps** — 6 of 48 rows, by up to 0.8 in the scores, where v0.14.0 agreed in all 48. The scores differ by as much in both versions (KL up to 0.39 now, up to 1.3 then), so neither is exact. Find the stage that makes the difference, first the choice of experts. `test_eight_moe_rows_match_greedy_on_both_attention_schedules` fails until then. It concerns requests that ask for drafts, which are off by default here.
- [ ] **Gemma 4: two drafting requests answer otherwise than each alone** — production's check rounds by the number of rows since `1cd290564`, and the test wants the same text. Run `test_live_packed_mtp_matches_independent_greedy_requests` with the exact check of `strict`, or compare as the quality rules say.
- [ ] **Qwen4's switch tests in full** — after `d6dac3419` one case of each of 11 files has passed. Five more files ran into a limit of 15 minutes: `expert_grid_owner`, `gr_iu8_owner`, `q4_iu8_owner`, `q4_iu8_prefill_owner` and `q8_selected_owner`. About two hours, because nearly every case loads Flash-Next again.
- [ ] **Qwen4-35B's copied drafts** — the test wants to see the MTP layer read a finished copy, and on this model it never did within 256 tokens, though the copies themselves were right. `test_qwen4exp_copies_keep_the_tokens_and_the_draft_layer` fails for the 35B and passes for Flash-Next.
- [ ] **The memory-pressure test stores too few prompts** — `test_clients_that_leave_while_memory_is_short` wants a stored prompt to make way, and for Qwen3.6 and the 27B only two are stored where two fit. Its prompts come from docs/ARCHITECTURE.md: it passes with the text of v0.14.0 on today's code, and fails with today's text and with three other texts. Choose prompts that are sure to store three. The comparison of answers after the pressure has not run with today's text.
- [ ] **Speed of Laguna, Inkling 2's Q8 route and Q8 decode** after the changes to their tests. About an hour.

## After v0.13.0

- [ ] **NemoChonk Nano's loss in Japanese** — production is 0.011 ± 0.007 nats/token worse than `strict` on the quality gate's Japanese texts. Small, within the limit of 0.02, but more than rounding. Find which FP16 or fused route causes it. See [MODEL-NEMOCHONK.md](docs/model-cards/MODEL-NEMOCHONK.md).

## v0.12.1 follow-up

- [ ] **gfx1151 stall guard remaps healthy waits** — any wait over 2 s is remapped every 2 s, including a 6 s prefill on a bare session. Decide on the wait length or a progress check; shortening it makes this worse.
- [ ] **gfx1151 stall reports** — rerun the single-file reproducer for longer on the Framework Desktop (0 stalls in 1,099 bursts over 60 s) and add the result to the upstream issue #10959.
- [ ] **Bare-session bulk prefill is slow** — about 1,000 tokens in 28 s, against 2 s through `LLM.generate()`.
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

- [ ] **W7900 (gfx1100): qualify screened output heads for Gemma 4 and Inkling 2 Mini.** Keep both production paths enabled pending measurements.
  - The shared kernels already register on gfx1100. Start with `489116f6b` (more head widths and BF16 inputs) and `tests/test_gpu_gguf_screened_head.py`. Test current `main`; no cherry-pick needed.
  - [Gemma 4 26B-A4B, UD-Q4_K_XL](benchmarks/experiments/2027-01-01-gemma4-screened-head-p8A8NZGSVrqO.md): `a61760fb8` screens packed greedy decode and MTP verification when every row needs only the winning token. Compare with and without drafts.
  - [Inkling 2 Mini, UD-Q4_K_M](benchmarks/experiments/2027-01-01-inkling2-screened-head-2JfoJDaxT78c.md): `8fde68326` screens single-request greedy decode. `872f66566` adds token suppression. Test with thinking off and force a forbidden winner to check full-head fallback.
  - [Qwen3.6-35B-A3B and Qwen3.8-27B](benchmarks/experiments/2027-01-01-qwen35-screened-head-7oDRZQ7GEMBf.md): `440bdf8dd` serves steps, checks and MTP drafts, recorded ones included, where the gfx1100 plan is a production one (`LaunchDecisionOwner.production`; the dense gfx1100 profile does not say so today). Compare answers of greedy, sampled and drafted requests, alone and together.
  - [Hy4.1 Flash](benchmarks/experiments/2027-01-01-hy41-screened-head-cDLGeJAIlqYo.md): gfx1151 only, nothing to check.
  - Check kernel correctness against the full head, force fallback and confirm which path ran.
  - Alternate screened and full-head runs through `hipengine serve` on identical prompts. Record peak device memory, latency and throughput for single and concurrent requests. Check whether screening saves time at W7900 memory bandwidth rather than assuming the Strix Halo gains transfer.

- [ ] **Inkling 2 Mini DFlash2 draft acceptance** — check `hipengine/loading/dflash.py` and `hipengine/speculative/dflash2_*` against the four llama.cpp#33073 requirements (embedding RMS-norm, visit-based `target_layer_ids`, softcap order, unpadded vocab selector). See [INKLING2-MINI-GGUF-EXECUTION.md](docs/campaigns/INKLING2-MINI-GGUF-EXECUTION.md).
- [ ] **VibeVoice-ASR** — production qualification (gfx1100 unverified, quality/listening gates). See [MODEL-VIBEVOICE-ASR.md](docs/model-cards/MODEL-VIBEVOICE-ASR.md).
- [ ] **VibeVoice TTS** — remaining qualification (held-out voices, Chinese, long turns, batching). See [MODEL-VIBEVOICE-TTS.md](docs/model-cards/MODEL-VIBEVOICE-TTS.md).
- [ ] **Qwen3.8-Flash-Next serving follow-up** — in progress. See [QWEN38FN-SERVING-FOLLOWUP.md](docs/campaigns/QWEN38FN-SERVING-FOLLOWUP.md).

## Machines

- **gfx1100**: TP=2 support (planned, unimplemented). See [QWEN38-27B-GFX1100-TP2.md](docs/campaigns/QWEN38-27B-GFX1100-TP2.md).
- **gfx1151**: prefix caching testing.
- **zbook**: new model implementations.
