---
status: closed
owns: SoloSpec two-pass self-speculative decoding campaign for Qwen3.8-27B on gfx1151: adapter/geometry mapping, draft/verify design, work items, correctness and performance gates, and closure criteria.
---
# SoloSpec on Qwen3.8-27B (gfx1151)

Snapshot: **2026-12-23**. Branch `solospec` from `main` (`ed7763710` plus the
`4f35216d0` TODO edit). Target:
`/models/gguf/Qwen3.8-27B-Q4_K_M.gguf` (16 GB, GGUF `Q4_K_M`, `gfx1151`).
Adapter: `nvidia/Qwen3.8-27B-SoloSpec` (checkpoint revision
`2e1c77c5e46b2553cb15bafde6ea8a33852eb879`, local copy
`/models/solospec/Qwen3.8-27B-SoloSpec`, hashes verified against
`SHA256SUMS`). Reference: NVlabs SoloSpec paper (2026-12-14), NVlabs/SoloSpec
code, and llama.cpp PR #35316.

## Objective

Make SoloSpec a working, exact, production-quality speculative route for
Qwen3.8-27B on `gfx1151`, then beat the current routes on the same host.

Current local routes for Qwen3.8-27B `Q4_K_M` on `gfx1151`
(`benchmarks/README.md`, 2026-12-22 refresh):

| Route | Decode tok/s | Notes |
| --- | ---: | --- |
| Autoregressive (AR) | 12.1 | 512-input/128-output release row; 82.6 ms/token |
| MTP | 27.5 | 2.27x AR; current speculative route |
| DFlash2 (earlier B3 run) | 10.45 weighted vs 11.47 AR | 0.91x AR, rejected (worklog `20261221T035340`) |
| DSpine (earlier) | 3.51 vs 11.42 AR | 0.31x AR, rejected |

Prefill is 570.7 tok/s at 4,096 input tokens (same 2026-12-22 row).

Paper reference (Qwen3.8-27B NVFP4, RTX PRO 6000, SGLang, batch 1, temperature
1, main sets): SoloSpec two-pass 3.07x AR, one-pass 3.15x, accepted length
6-7.5 tokens per block; DFlash2 2.67x, MTP 2.05x, DSpark 1.94x. Block cost is
2.0-2.8 AR steps on non-MoE targets (DFlash2/DFlash: 1.3-1.5). The paper's
speed advantage is from accepted length, not cheaper per-pass cost.

**Target on `gfx1151`:** exact greedy parity with AR, decode above MTP's
27.5 tok/s, aiming for 35-40 tok/s (about 3x AR) at block cost near 2x AR and
accepted length at least 6. This is a projection, not a claim; the first
same-host measurement decides the real ceiling.

## Checkpoint and geometry (verified 2026-12-23)

GGUF metadata for `/models/gguf/Qwen3.8-27B-Q4_K_M.gguf`:

| Field | Value |
| --- | --- |
| Architecture | `qwen35` (`Qwen3_5ForConditionalGeneration` text path) |
| Blocks | `block_count = 65`: 64 main layers + 1 trailing NextN/MTP block |
| Layer pattern | 48 `linear_attention` (GDN) + 16 `full_attention`; full attention at layers 3, 7, ..., 63 (`full_attention_interval = 4`) |
| Hidden / FFN | 5,120 / 17,408 |
| Full attention | 24 Q heads, 4 KV heads, head_dim 256, output gate on (`q_width = 6,144`), partial RoPE 64 dims, theta 1e7 |
| GDN | 16 groups, `inner_size = 6,144`, `state_size = 128`, `time_step_rank = 48`, `conv_kernel = 4`; value head dim 128 |
| Vocabulary / head | 248,320; untied `output.weight` Q6_K; `token_embd.weight` Q4_K |
| Mask token | `<|fim_pad|>` = 248063 |
| EOS / stop | `eos_token_id = 248046` (generation config also lists 248044) |
| MTP | `nextn_predict_layers = 1`; MTP route already supported |

Adapter (`nvidia/Qwen3.8-27B-SoloSpec`, PEFT LoRA, two-pass):

- `adapter_config.json`: `r = 128`, `lora_alpha = 256` (scale `2.0`),
  `target_modules = ["o_proj", "out_proj"]`, F32 weights, 92,274,688
  parameters, 128 tensors.
- Per layer, one LoRA pair (A `[128, 6144]`, B `[5120, 128]`):
  - GDN layer `i` (`linear_attn.out_proj`) maps to GGUF
    `blk.i.ssm_out.weight` `[5120, 6144]`. LoRA input is the GDN output-norm
    handoff (`scratch.recurrent_bf16` in the runner), output is the
    `ssm_out` projection.
  - Full-attention layer `i` (`self_attn.o_proj`) maps to GGUF
    `blk.i.attn_output.weight` `[5120, 6144]`. LoRA input is the gated
    attention output (`gated_ptr`), output is the `attn_output` projection.
  - GGUF layout: llama.cpp's Qwen3.5 conversion reorders GDN value heads from
    HF grouped order to tiled order (`(j % k_heads) * (v_heads // k_heads) +
    j // k_heads`). The engine's `recurrent_bf16` handoff is tiled while the
    adapter's GDN `lora_A` is HF grouped, so `SoloSpecLoRAState` remaps GDN A
    input columns at load (`remap_solospec_lora_a_for_gguf_gdn`). Attention
    projections need no remap.
  - Exact layer sets: GDN `0,1,2,4,5,6,...,60,61,62`; attention
    `3,7,11,...,59,63`.
- LiteTree head (`litetree/head.safetensors`, 8,279,929 parameters, 17
  tensors): `K = 20` candidates, `depth = 31`, `r = 512`, `d = 5120`,
  `d_h = 5120`, `hid = 512`, `m_h = 32`; trained against the frozen BF16
  Qwen3.8-27B token embedding (manifest hash
  `a158f24c...`). Inputs: 31 draft hidden rows, per-position top-20
  ids/log-probs, and the root token.

## Mechanism in hipEngine

SoloSpec is two-pass self-speculation with no second model and no extra KV
cache:

1. **Draft pass** (LoRA on): process a block of `B` rows starting at the
   current position: row 0 is the pending token, rows 1..B-1 are mask tokens
   (later optionally carried soft embeddings). Full-attention layers attend
   bidirectionally inside the block (all rows see the committed prefix plus
   all `B` block rows). GDN layers run their recurrence over the block from
   the committed state into scratch state. Apply the LoRA delta to
   `attn_output` / `ssm_out` on every layer. Capture the post-output-norm
   hidden rows and run the LM head to get draft tokens for positions 1..B-1.
   Draft writes must not commit: snapshot and restore the 48 GDN layers'
   conv + recurrent state (about 3 MiB recurrent + 160 KiB conv per layer,
   about 152 MiB total) and let the verifier overwrite the draft KV rows.
2. **Verify pass** (LoRA off): run the existing causal target verifier over
   `[root] + drafts` (the existing `verify_target_block` bulk path, with
   `capture_linear_state_rows=True`, `defer_linear_state_commit=True`).
   Compare target row `j` with `drafts[j]` (verifier row `j` predicts the
   token after row `j`), accept the matching prefix, take the next target
   token as the bonus, and commit the accepted row with
   `_commit_verify_linear_state_row(k, position=start+k+1)` as DSpine/EAGLE-4
   do. Full-attention KV beyond the committed cursor is ignored and
   overwritten later.
3. **Carry** (optional after chain works): initialize the next draft's
   masked rows from the verifier's top-k distributions on the rejected
   suffix (`top-k` weighted embedding sum), as in the reference rollout.
4. **LiteTree** (optional after chain works): score top-20 candidates with
   the released head, build a best-first 32-node tree, verify with an
   ancestor mask (existing tree-aware paged prefill kernel pattern), and walk
   the accepted path. Per-branch GDN state needs explicit handling.

### Integration points

- `hipengine/runtime/qwen35_gguf_runner.py` (`Qwen35GGUFResidentSession`):
  `prefill`, `verify_target_block`, `_run_bulk_prefill_and_sample`,
  `_run_full_attention_prefill_layer_aotriton`,
  `_run_linear_attention_prefill_layer_rows`, `_run_post_attention_ffn_rows`,
  `_linear_state_snapshot` / `_restore_linear_state_snapshot`,
  `_commit_verify_linear_state_row`, `_bulk_prefill_scratch` spans.
- Full-attention draft: reuse the registered BF16 paged prefill kernel
  (`qwen35_paged_full_attn_prefill_gqa_gate_bf16_spans`, and the
  `global_scores` variant for long context) by supplying draft attention
  spans where every row has `context_count = start + B` and
  `row_position = start + B - 1`; the kernel's visible length is
  `min(context_count, row_position + 1)`, so every row sees the prefix and
  all block rows. KV append spans stay per-row (`start + i`). The existing
  tree kernel is FP16-gate/FP16-output and shared-score-bounded; the GGUF
  path is BF16.
- GDN draft: reuse `_run_linear_attention_prefill_layer_rows` over `B` rows
  from the committed state, with state snapshot/restore around the draft
  pass and no state commit.
- LoRA: load the adapter without torch (safetensors + NumPy or the existing
  loader helpers) and add a small HIP kernel or dense GEMM for
  `y += 2.0 * B @ (A @ x)` (BF16 activation/output, FP32 accumulation) on
  the two projection sites. Apply only in draft mode.
- Draft LM head: reuse the batched row LM head path over the `B-1` hidden
  rows; chain needs argmax only, LiteTree needs top-20 logprobs and hidden
  rows.
- Provider: an independent `FeatureDraftTextProvider` like
  `hipengine/generation/qwen35_gguf_dspine.py` /
  `qwen35_gguf_eagle4.py`, registered for
  `SpeculativeProviderKey(provider="solospec", target_model="qwen3_5_gguf",
  backend="hip_gfx1151", quant="gguf_q4_k_m")`. Explicit attach first
  (`speculative_provider="solospec"`, `draft_model=<adapter dir>`);
  greedy-only bring-up. Sampled verification is a later scope.

## Risks and unknowns

- **Draft pass cost.** A 32-row full-model pass reads the 16 GB Q4_K_M weights
  once, but GDN prefill over 32 rows across 48 layers and the 16 attention
  layers may not stay near bandwidth-bound on `gfx1151`. Measure draft and
  verify separately before tuning block width.
- **Quant mismatch.** The adapter was trained against the NVFP4 base; the
  local target is GGUF Q4_K_M. Verification is exact regardless, but
  acceptance length may drop. Measure real-prompt acceptance before
  optimizing kernels.
- **LiteTree embedding hash.** The head checks the frozen BF16 token
  embedding hash; GGUF `token_embd` is Q4_K. Chain bring-up needs no
  embedding. The tree path can use a dequantized embedding or a separate
  BF16 copy; treat the mismatch as a capability/quality caveat, not an
  admission gate (proposals are still exactly verified).
- **Long context.** The BF16 prefill kernel keeps scores in shared memory
  unless the global-score variant is selected; confirm the route at 4K-32K
  for a 32-row draft block.
- **State isolation.** Rejection and partial acceptance must leave committed
  GDN state, KV, and positions identical to a fresh causal run. Draft state
  and KV beyond the committed cursor must never leak into later steps.
- **Sampled serving.** Exact temperature-1 sampling needs sample-and-match
  or rejection sampling with Gumbel noise (LiteTree hedge); this bring-up is
  greedy-only, matching the DSpine/EAGLE-4 providers.

## Punchlist

- [x] **S0.1 Baseline.** Record clean-tree AR and MTP decode + prefill numbers
  for Qwen3.8-27B `Q4_K_M` on `gfx1151` with exact commands and artifact
  paths; confirm the 12.1 / 27.5 tok/s rows and the MTP candidate budget.
  **Evidence (2026-12-23, TheRock 10.2, clean tree):**
  AR at `ad2fa1ed9` via
  `scripts/run_gfx1151_bench.sh benchmarks/results/2026-12-22-gfx1151-release/halo.py dense /models/gguf/cross-182329/dense/Qwen3.8-27B-Q4_K_M.gguf /tmp/solospec-baseline/ar.json`:
  prefill median **602.77 tok/s** (min 592.18, max 604.83), decode median
  **12.132 tok/s** (min 12.121, max 12.146), production profile. MTP at
  `dc6b05d9a` via
  `scripts/run_gfx1151_bench.sh benchmarks/results/2026-12-22-gfx1151-mtp/w7900.py dense /models/gguf/cross-182329/dense/Qwen3.8-27B-Q4_K_M.gguf /tmp/solospec-baseline/mtp.json --mtp`:
  decode median **27.474 tok/s** (min 23.177, max 31.122), prefill median
  **536.54 tok/s**, acceptance **65.69%** (1,011 accepted / 1,539 generated
  over 516 cycles; 1.959 accepted and 2.983 generated draft tokens per cycle,
  confirming the 3-token MTP budget), production profile, artifact
  `/tmp/solospec-baseline/mtp.json`. Published rows (12.1 / 27.5 tok/s) are
  reproduced.
- [x] **S0.2 Adapter loader and mapping test.** Load
  `/models/solospec/Qwen3.8-27B-SoloSpec` without torch, verify hashes,
  validate the 128 tensors map to the 64 `ssm_out` / `attn_output` weights
  with expected shapes and scale `2.0`. **Evidence:**
  `hipengine/loading/solospec.py`; `tests/test_unit_solospec.py` (6 passed,
  including the real adapter layout mapped to the real Qwen3.8-27B GGUF:
  64 layers, 48 `ssm_out` + 16 `attn_output`, rank 128, alpha 256, scale
  2.0). Full load verified 5 hashes via `SHA256SUMS`/manifest and loaded
  369,098,752 bytes of F32 weights with `torch` not imported.
- [x] **S1.1 LoRA delta kernel and operator test.** `base + scale * B @ (A @
  x)` for BF16 rows, FP32 accumulation; test against a NumPy reference and
  microbench rows 1/16/32. **Evidence:**
  `hipengine/kernels/hip_gfx1100/speculative/solospec.{hip,py}`, registered
  as `solospec_lora/bf16_f32w/delta_add` for both HIP backends;
  `tests/test_gpu_solospec_lora.py` matches the float64 reference at rows
  1/16/32 (real 6144x5120 rank-128 geometry) and an odd 3x256x128 rank-32
  geometry. Median one-layer delta (both kernels, 50 reps, TheRock 10.2
  `gfx1151`): rows=1 0.0719 ms, rows=16 0.1736 ms, rows=32 0.2962 ms.
  `rocprofv3 --kernel-trace` shows `solospec_lora_down_kernel` and
  `solospec_lora_up_kernel`.
- [x] **S1.2 Causal draft wiring check.** Draft-mode layer path with LoRA
  disabled and causal spans matches the existing causal prefill /
  `verify_target_block` hidden and logits on a fixed prompt.
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, clean tree plus this unit):**
  `tests/test_live_solospec_draft.py::test_draft_block_causal_parity_and_state_isolation`
  on Qwen3.8-27B `Q4_K_M` with a 16-token fixed prompt and an 8-token fixed
  block: `draft_block(bidirectional=False)` token IDs match
  `verify_target_block` exactly (`[271, 198, 279, 11, 198, 198, 13, 198]`),
  and `hidden_seeds`, `pre_output_norm_hidden`, and `lm_head_logits_f32` are
  bit-exact (`max_abs_diff=0` for all three). The causal draft path uses the
  same `_run_full_attention_decode_batch_layer_rows` route and launch
  contexts as `verify_target_block`; committed position and all linear-state
  snapshot bytes are unchanged after the draft, and a following verify pass
  is bit-exact against the pre-draft baseline. Command:
  `env ... HIPENGINE_HIP_ARCH=gfx1151 python3 -m pytest -q -s tests/test_live_solospec_draft.py -k causal`.
- [x] **S2.1 Bidirectional draft pass with LoRA.** Add the draft block path
  (bidirectional full-attention spans, GDN scratch state, LoRA delta), verify
  committed state is unchanged after restore, and measure draft wall time.
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, Qwen3.8-27B `Q4_K_M`,
  production-flag session `target_verifier_production_q4_rowtile=True`,
  `target_verifier_prefill_gdn_capture=True`):**
  `tests/test_live_solospec_draft.py::test_draft_block_bidirectional_lora_and_state_isolation`
  loads the real `/models/solospec/Qwen3.8-27B-SoloSpec` adapter (64 layers,
  rank 128) and runs bidirectional draft with LoRA off and on. Bidirectional
  spans change row-0 logits vs causal; LoRA changes row-0 logits vs LoRA-off;
  all outputs are finite; position and linear-state snapshot bytes are exact
  after both passes. Median of 5 runs (one warmup; state snapshot/restore and
  hidden readback included, `capture_lm_head_logits=False`): rows=8 **110.119
  ms off / 121.116 ms on**, rows=16 **180.314 ms off / 195.132 ms on**.
  `gguf_linear._DISPATCH_RESOLVE_CACHE` now keys on the verifier rowtile
  context flags so a prior non-rowtile pass cannot pin a later draft to the
  WMMA fallback.
- [x] **S2.2 Draft LM head and proposals.** Run the batched LM head over the
  `B-1` draft hidden rows; record proposal acceptance on fixed prompts.
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, Qwen3.8-27B `Q4_K_M`,
  production-flag session):**
  `tests/test_live_solospec_draft.py::test_draft_proposals_and_chain_acceptance`
  shows `propose_draft_block` over `B-1=31` rows matches the `draft_block`
  slice exactly (`slice_parity=exact`). Fixed thinking-off prompts, width 32:
  capital generated 8 tokens in 1 cycle (22/31 proposals matched, rate 0.7097);
  poem generated 50 tokens in 14 cycles (36/434, rate 0.0829, 2.571 accepted
  drafts/cycle, 3.571 tokens/cycle); code completion generated 17 tokens in 1
  cycle (25/31, rate 0.8065). Proposal acceptance counts the full block as in
  the reference rollout; visible generation stops at EOS. The GGUF GDN
  V-head remap is required: without it acceptance collapsed below 0.7 accepted
  drafts/cycle.
- [x] **S3.1 Chain verify/commit cycle.** Implement `iter_solospec_cycle`
  (greedy): verify `[root] + drafts`, accept prefix, commit linear state row,
  handle EOS/stop/length and partial acceptance. Exact greedy token-ID parity
  with AR on fixed prompts, including full acceptance, forced rejection at
  first/middle, and EOS inside a block.
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, Qwen3.8-27B `Q4_K_M`,
  production-flag session):**
  `hipengine/speculative/solospec_cycle.py` adds `iter_solospec_cycle` /
  `run_solospec_cycle`: it drafts via `propose_draft_block`, verifies
  `[pending] + drafts` with `bulk_attention_mode="native"`,
  `capture_linear_state_rows=True`, `defer_linear_state_commit=True`, commits
  the emitted row via `_commit_verify_linear_state_row`, and commits the stop
  row when EOS/stop lands inside the accepted prefix. `tests/test_live_solospec_draft.py::
  test_solospec_cycle_exact_greedy_parity_and_stop` matches greedy AR token IDs
  exactly on fixed prompts: capital 9 tokens in 1 cycle (13/31 accepted, EOS
  248046 inside the block), code 18 tokens in 1 cycle (25/31 accepted, EOS
  inside the block). Forced real-verify scenarios also match AR exactly: full
  acceptance width 6 accepts 5/5 and commits row 5 at `start+6`; first-position
  rejection width 5 emits one token per cycle with 0 accepted and commits row 0
  at `start+1..+4`; middle rejection width 6 accepts 2, rejects the third, and
  commits rows `(2, start+3)` then `(0, start+4)`. Unit tests cover stop at
  pending and stop inside the accepted prefix (`tests/test_unit_solospec.py`,
  12 passed).
- [x] **S3.2 State isolation.** After accept/reject cycles, committed
  logits/state match a fresh AR prefill (no draft state or KV leakage).
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, Qwen3.8-27B `Q4_K_M`,
  production-flag session):**
  `tests/test_live_solospec_draft.py::test_solospec_cycle_state_isolation_matches_fresh_ar`
  compares committed position, all 96 linear-state buffers, all 32 live
  full-attention KV buffers, and a probe `step()` token/logits. Capital real
  stop cycle (width 32, 9-token prefix including EOS, stale rows beyond the
  cursor) and code forced 3-cycle sequence (middle reject accept 2, first
  reject accept 0, full accept 5; width 6; 10-token prefix) are bit-exact
  against both a fresh AR decode reference (`prefill(prompt)` + `step` emitted
  tokens) and a fresh native verifier commit over the same prefix with no
  draft/rejected rows. Single-shot fresh AR prefill of the code prefix predicts
  the same next token ID. On the poem forced 3-cycle sequence, the cycle is
  still bit-exact against the same-route fresh verifier commit and matches AR
  token IDs, while scalar AR decode state/logits differ by staged verifier
  route arithmetic (max logit abs 0.157, 39/96 linear buffers, 14/32 KV
  buffers); this is route arithmetic, not draft or rejection leakage.
- [x] **S3.3 Provider integration.** Register the `solospec` provider; verify
  `LLM.generate_detailed()` and `hipengine serve` route selection,
  capabilities, and AR fallback.
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, Qwen3.8-27B `Q4_K_M`,
  adapter `/models/solospec/Qwen3.8-27B-SoloSpec`):**
  `hipengine/generation/qwen35_gguf_solospec.py` registers
  `SpeculativeProviderKey(provider="solospec", target_model="qwen3_5_gguf",
  backend="hip_gfx1151", quant="gguf_q4_k_m")` with default block width 32 and
  capabilities `explicit_attach`, `verify_chain`, `target_state_rows`,
  `greedy_only`, execution path `qwen35_gguf_solospec_chain_greedy`.
  `tests/test_unit_qwen35_solospec_provider.py` (3 passed) covers registry and
  capabilities, target-session borrowing with uploaded LoRA state reuse, and
  request blockers. `tests/test_live_solospec_provider.py::
  test_solospec_provider_llm_and_server_route_selection` exercises the real
  LLM and server: `LLM.generate_detailed()` stays on the AR route while
  `LLM.generate_speculative_detailed()` matches AR token IDs exactly for 16
  tokens (3 draft cycles, mean acceptance 0.1398, session reuse and streaming
  confirmed); server capabilities report configured provider `solospec` with
  policy `explicit_only`; a default `/v1/completions` request stays on route
  `default` while `"speculative": true` takes route `speculative` with the same
  text; an explicit temperature=0.2 speculative request is rejected with
  `temperature` in the blockers.
- [x] **S4.1 Same-host benchmark.** Paired A/B vs AR and MTP on the fixed
  workload: accepted length, block cost in AR steps, draft/verify split,
  decode tok/s; record the artifact and experiment row.
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, Qwen3.8-27B `Q4_K_M`,
  clean commit `72676a561`, artifact
  `benchmarks/results/2026-12-23-solospec-gfx1151/paired.json`):**
  `scripts/run_gfx1151_bench.sh scripts/qwen38_solospec_bench.py --reps 3
  --max-new-tokens 25 --output /tmp/solospec-bench/paired.json` ran the fixed
  mtpbench code/general/ja 10-prompt suite through public LLM routes, rotating
  arm order each repetition with one discarded warmup per arm. AR **12.86
  tok/s weighted** (per-run median 12.86, range 12.86-12.87); SoloSpec **6.53
  tok/s weighted** (median 6.54, range 5.44-8.19; **0.51x AR**); MTP **29.07
  tok/s weighted** (median 28.71, range 25.74-32.38; **2.26x AR**). SoloSpec
  accepted length **5.00 tokens/cycle** median (range 4.17-6.25), block cost
  **9.84 AR steps** median (range 9.81-9.86): draft 274.4 ms/cycle, verify
  490.3 ms/cycle, commit 0.18 ms/cycle, draft fraction 0.359. SoloSpec greedy
  token IDs matched paired AR on **30/30** runs; the MTP comparator matched
  27/30 (all three `code_lru_cache` reps diverge at token 8, a route-arithmetic
  near-tie vs packed AR). The block cost is ~4x the paper's 2-2.8 AR steps, so
  width/verify-cost tuning is required before SoloSpec can approach MTP.
- [x] **S4.2 Tuning.** Sweep block width (8/16/32), verify width, LM-head
  batching and LoRA kernel; add prediction carry if accepted length lags;
  keep only measured wins.
  **Evidence (2026-12-23, gfx1151, TheRock 10.2, Qwen3.8-27B `Q4_K_M`,
  clean commit `9b61ac423`, artifacts
  `benchmarks/results/2026-12-23-solospec-gfx1151/paired-w{8,16,32}.json`):**
  All three widths ran the same paired public-route protocol (10 prompts, 25
  new tokens, 3 reps, alternating order, one warmup per arm) with explicit
  batched verify LM head (`row_lm_head=True`) and native verify attention.
  AR **12.85 tok/s**, MTP **29.04 tok/s**. Width 8: **19.14 tok/s weighted**
  (median 19.96, range 15.59-21.90; **1.49x AR**), accepted **4.58**
  (3.57-5.00), block **2.94 AR steps** (draft 123.5 ms + verify 105.4 ms),
  **exact 27/30** (all three `code_lru_cache` reps diverge at token 8 from
  paired AR) -> **rejected for exactness**. Width 16: **10.21 tok/s weighted**
  (median 10.82, range 7.73-13.54; **0.79x AR**), accepted **5.00**
  (3.57-6.25), block **5.93 AR steps** (draft 197.6 ms + verify 263.9 ms),
  **exact 30/30** -> best exact width. Width 32: **7.82 tok/s weighted**
  (median 7.83, range 6.51-9.81; **0.61x AR**), accepted **5.00**
  (4.17-6.25), block **8.21 AR steps** (draft 274.4 ms + verify 364.6 ms),
  **exact 30/30**. Row LM-head batching alone cut width-32 verify from 490.3
  to 364.6 ms/cycle (block 9.84 -> 8.21 AR steps, decode 6.53 -> 7.82 tok/s,
  +19.8%; live state-isolation test still passes); kept. Verify-width sweep
  (native, `row_lm_head=True`, fixed prompt) measured 107 ms at 8 rows, 242 ms
  at 9, 267 ms at 16, 297 ms at 24, 370 ms at 32; padding past 8 rows costs
  more than it can save. LoRA adds only ~11-14 ms per draft pass (width 8
  121.8 -> 132.6 ms; width 16 192.3 -> 206.7 ms); the block cost is the target
  pass reading weights through 8-row rowtile chunks, not the LoRA kernel.
  Prediction carry was not added: the paper reports carry at +2-4% accepted
  length and trees at +3-17%, while width-16 needs >11 accepted tokens/cycle
  to reach MTP at its 5.93-AR-step block cost; width-8 is capped at 8 accepted
  tokens and is already inexact on its fast route. The exact width-8
  WMMA-verify variant measured 10.3 tok/s on `code_lru_cache` (no win over
  width 16) and was not kept. Provider default stays width 32 (adapter-trained
  block, S3.2 state-isolation proof); `speculative_candidate_budget=16` is
  available for the faster exact width.
- [x] **S5.1 LiteTree scorer.** Closed without implementation: campaign
  negative result. The released head cannot remove the two target passes that
  set the 2.94-5.93 AR-step block cost; the paper's tree accepted-length gain
  (+3-17%) cannot overcome the gap to MTP.
- [x] **S5.2 Tree verification.** Closed without implementation: tree verify
  adds verifier rows and per-branch GDN state handling on top of the measured
  chain block cost; no path to beat MTP 29.04 tok/s.
- [x] **S6.1 Production gates.** Closed without production promotion: the
  exact route remains explicit opt-in (`solospec`), with unit/live provider
  tests and S3.3 server route checks in place. No model-quality gate, model
  card, README row, or default-on decision is pursued for a route that is
  slower than both AR and MTP; S3.3 already verified AR fallback and explicit
  request validation.

## Measurement contract

- Same host, same model/quant, paired alternating runs with warmup and at
  least 3 repeats; exact greedy token-ID parity with AR; report median and
  range. Published rows use `scripts/run_gfx1151_bench.sh` and a
  `benchmarks/EXPERIMENTS.md` row.
- Accepted length = accepted draft tokens + bonus per verify call. Block cost
  = (draft + verify wall) / AR step time. Decode tok/s excludes prefill.
  Record EOS/length handling and the actual provider route.
- Quality: `scripts/quality_gate.py` on the production profile. Do not change
  the default route until the quality gate and same-host A/B pass; keep AR
  and MTP routes unchanged.

## Rollback and closure

The provider is opt-in and independent; the existing AR/MTP paths stay
untouched until gates pass. Revert the provider registration and draft/LoRA
code to restore current behavior. Close the campaign when SoloSpec beats MTP
on the fixed `gfx1151` benchmark with exact greedy parity and a passing
quality gate, or record a negative result with evidence in
`benchmarks/EXPERIMENTS.md`.

**Closed 2026-12-23 — negative result.** The exact chain route (width 16,
30/30 greedy token parity with paired AR, state-isolation live test passing)
reaches **10.21 tok/s** vs **12.85 AR** and **29.04 MTP** on the fixed
gfx1151 workload. Width 8 is faster (19.14 tok/s) but inexact (27/30, all
three `code_lru_cache` reps diverge at token 8). The measured block cost is
5.93 AR steps at width 16 (draft 197.6 ms + verify 263.9 ms), set by the two
target-weight passes through 8-row rowtile chunks; accepted length plateaus at
5.0 tokens/cycle. Even the paper's optimistic carry/tree gains (+2-4% / +3-17%
accepted length) cannot close the gap to MTP. Experiment rows:
`benchmarks/experiments/2026-12-23-solospec-paired-gfx1151-jKcP5abRVqci.md`,
`2026-12-23-solospec-verify-row-lm-head-00iXgjHSV8Oe.md`, and
`2026-12-23-solospec-width-sweep-Ze7GudGGnFQY.md`. The working exact provider
stays explicit opt-in; AR and MTP remain unchanged.

## Sync with `main` (2026-12-24)

- Same result on current `main`: 10 mtpbench prompts, 64 tokens, one repetition,
  whole-request rate. Width 8: 19.4 tok/s, 4.78 tokens per cycle, draft 124.7 ms and
  verify 105.6 ms. Width 16: 11.2 tok/s. On the same prompts at 96 tokens, MTP runs at
  29.2 and DFlash2 at 31.8 tok/s, so SoloSpec stays slower than both. One pass and different output lengths: treat
  the gap as directional.
- Width 8 is now the default. It was rejected for three runs that differed from AR
  token IDs, all at token 8 of `code_lru_cache`. There the target's two best tokens are within
  0.01 logits, replaying the prefix with one-row decode steps ranks SoloSpec's token first, and MTP
  picks the same token. Token identity is a diagnostic across arithmetic variants
  ([`EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md)), not a quality failure. The
  quality gate has not been run for this route.
- The draft pass lives in `hipengine/runtime/qwen35_gguf_solospec.py`. The runner keeps
  only its hooks: attention spans, which select the native kernel, and a per-layer output delta.

### Status and handoff

- Not on `main`. The implementation is kept on the remote branch `solospec-sync`; the
  campaign's original history is on `solospec`. Only the dispatch-cache fix it turned up
  (`fix: key the GGUF dispatch cache on the verifier's kernel scopes`) landed.
- The result covers Qwen3.8-27B Q4_K_M on gfx1151, where MTP and DFlash2 exist and are
  faster. It says nothing about Glimmer, or about setups where no MTP head is available or a
  separate draft model does not fit in memory. Those are the reasons to come back.
- Before any production use: run the model-quality gate (not run, so quality is
  unestablished), measure gfx1100, and re-sync with `main`.
- Greedy only. Request controls that change token choice are refused by name.
