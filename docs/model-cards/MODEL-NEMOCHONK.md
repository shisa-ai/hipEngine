---
status: current
owns: Mistral Large 5 / NemoChonk model support: text runtime, MTP drafter, measured gfx1151 performance, and open limits.
---
# MODEL-NEMOCHONK.md — NemoChonk / Mistral Large 5 on hipEngine

Status: **implemented, text + Pixtral vision, structured outputs and tool calling, `gfx1151` validated** (2026-12-19).

The pinned checkpoint is `mistralai/NemoChonk-Nano-95B-A7B-Preview`
(snapshot `9cd610c3f4de49ebdaed5ca745acee74757713d6`). hipEngine runs its
text decoder and checkpoint MTP head from the original safetensors layout:
BF16 trunk weights plus MXFP4 routed-expert banks, with no GGUF conversion and
no torch import on the generation path. The default generator additionally
keeps per-output-channel symmetric INT8 copies of the dense BF16 projections
(target and MTP; embed and LM head stay BF16; router-gate decode rows <= 8 use
packed Q8 G32 with BF16 prefill) for decode-batch and
exact-verification rows (rowtile4/8/16, with 16-row chunks above sixteen rows),
while multi-token prefill above four rows and the direct-generator `strict`
profile use the BF16 trunk. The default serving runner owns up to eight
per-request GDP/MQA state slots backed by a shared paged KV pool with
`KVLiveSpans` block tables, copy-on-write pages and retained shared prefixes
for AR and MTP rows (default capacity eight); it batches independent AR and MTP
rows through shared weight passes. Greedy tokens and MTP drafts are found with a
[sketch of the LM head](../KERNELS.md#screened-output-head) and exact products. The checkpoint declares FP8 for its
sparse indexer (trunk and MTP) and trunk KV cache; `HIPENGINE_NEMOCHONK_FP8=auto`
follows those flags, storing E4M3FN codes with UE8M0 scales and dequantizing for
attention. `HIPENGINE_NEMOCHONK_FP8=off` selects the BF16 diagnostic path, and
`indexer`, `kv`, or `both` force individual paths. The checkpoint's Pixtral
vision tower, 2x2 patch-merge projector and language adapter are implemented
for [images in any message](../API.md#images-in-a-conversation) on `gfx1151`.

## Reasoning controls

NemoChonk's checkpoint accepts `[MODEL_SETTINGS]` reasoning efforts `low`,
`high`, and `max`; the default is `high`, and there is no off mode. Standard
names resolve by nearest native level: `minimal`/`low`→`low`,
`medium`/`high`→`high`, and `xhigh`/`max`→`max`, with the resolved level
reported in the response when rounding occurred. Off aliases return HTTP 400
naming `low`, `high`, `max`. Thinking budgets are unsupported: explicit budget
fields return a parameter-specific HTTP 400 before sampling. See
[Reasoning controls](../reference/REASONING-CONTROLS.md).

## Geometry and model contract

| Component | Pinned checkpoint value |
| --- | --- |
| Decoder blocks / hidden width | 40 / 3072 |
| Mixer pattern | 32 GDP linear-attention blocks + 8 sparse-MQA blocks |
| Sparse MQA | 16 query heads, 1 KV head, head dim 256; indexer 4 heads × 128, top-k 2048 |
| GDP | 24 qk heads × 128, 24 v heads × 64, convolution kernel 4, 3 Householder reflections |
| Wide residuals | 3 residual streams |
| FFN | 28 latent-MoE blocks + 4 dense blocks (width 12288); 8 mixer-only blocks |
| Latent MoE | 512 experts, top-10, expert latent 768, expert hidden 4096, 1 shared expert, routed scale 3.16 |
| Normalization / activation | RMSNorm eps 1e-5; activation clamp scale 16 |
| Vocabulary / head | 262144, untied BF16 LM head |
| Context | checkpoint declares 1,048,576; the default is that or [what memory holds](../API.md#context-length), and at least 32768; set `max_sequence_length` or `--max-context-tokens` to choose |
| KV pool | requests and stored prefixes share pages: 4 GiB, or one full context if that is larger, or every slot (at least four with the prefix cache on) at full context if that is smaller. A request reserves its prompt and output limit and queues until they fit |
| Stored prefixes | recurrent state at the last 512-token position of a prompt, and at the one before if the prompt ends within 32 tokens behind it; 28 MB each, within a quarter of the free memory and at most 32 GiB; their KV pages are shared with the pool. Earlier turns of a conversation are dropped first. A beginning that several prompts share counts as much as a latest turn |
| Prompt calls | 8192 tokens until a request generates, then 512; stops where the prefix cache stores a state |
| MTP head | single layer, depth 3, MoE with shortcut, Megatron norm strategy, sparse MQA indexer |
| Vision | Pixtral tower: 30 layers, hidden 2048, 16 heads, intermediate 6144, patch 14, spatial merge 2, image size 1540; `patch_merge` projector with pre-projector LayerNorm, GELU-tanh and no adapter bias; image/break/end token ids 10/12/13 |

The 40-block `hybrid_layer_pattern` maps each checkpoint sublayer index to one
decoder block; MTP tensors are mapped separately from the `mtp_*` prefix.

## Implementation map

| Owner | Responsibility |
| --- | --- |
| `hipengine/models/nemochonk.py` | spec parsing, sublayer/block mapping, weight-name mapping, vision config, model plugin and MTP serving declaration |
| `hipengine/loading/nemochonk.py` | safetensors source planning, BF16 trunk upload, MXFP4 expert-bank packing, MTP tensor planning, vision tensor planning/reading |
| `hipengine/tokenization/nemochonk.py` | Tekken v15 tokenizer, special tokens, Mistral v15 chat rendering with tools, tool results and image parts |
| `hipengine/runtime/nemochonk_reference.py` | NumPy reference for GDP, wide residuals, sparse attention, MoE and MTP |
| `hipengine/runtime/nemochonk_device.py` | resident device runner with per-slot GDP/MQA state, paged `KVLiveSpans` KV store, the state that a stored prompt consists of (`NemochonkSlot`), batched row-sliced forward, GDP snapshots, sparse MQA/indexer, grouped and sorted MoE, dense projections, MTP runner, staged pread loader and parallel W8 quantization |
| `hipengine/kernels/hip_gfx1151/nemochonk.hip` + `.py` | HIP glue kernels: normalization, wide residuals, GDP convolution/recurrence, paged and flat sparse MQA/indexer (BF16 and FP8), WMMA sparse/dense MQA prefill attention, FP8 E4M3/UE8M0 quantization, MXFP4 grouped/sorted experts, router top-k |
| `hipengine/kernels/hip_gfx1100/linear/dense_gemv.hip` + `.py` | shared BF16 GEMV, row-tile and WMMA prefill kernels used by NemoChonk |
| `hipengine/kernels/hip_gfx1100/quant/w8a16_linear.hip` + `.py` | W8A16 dense-trunk lowp GEMV and bitwise-matching four/eight/sixteen-row row-tile linear |
| `hipengine/generation/nemochonk.py` | generator, scheduler-owned batched AR/MTP resident runner, chat rendering, AR/MTP loops, sampling, stops, serving-plan resolver, grammar masks and tokenizer-aware JSON close forcing |
| `hipengine/chat/nemochonk.py` | Mistral v15 `[THINK]`/`[TOOL_CALLS]` reasoning and tool-call parser |
| `hipengine/generation/grammar.py` | Tekken tokenizer adapter, Mistral v15 special-token tool grammar and optional `[THINK]` prefix wrapper |
| `hipengine/generation/nemochonk_multimodal.py` | Pixtral image preprocessing, patch columns and image token layout |
| `hipengine/runtime/nemochonk_vision.py` + `hipengine/kernels/hip_gfx1100/vision/pixtral_vision.hip` + `.py` | Pixtral vision tower, patch-merge projector and language adapter on device |

The device runner keeps all trunk weights, expert banks, paged KV storage, GDP
state and MTP weights resident. Sparse MQA uses dense attention while the
visible context is within `min(index_topk, 2048)` and the indexer-selected
sparse path afterward. On the production FP8 KV path, multi-token dense and
sparse MQA prefill at the 16-head x 256-dim geometry use the WMMA attention
kernel; the strict flash and scalar kernels remain the fallback for other
geometries, BF16 KV caches and exact-arithmetic verification. MTP verification
keeps each request's root token and drafts together. It splits the batch into
as many target passes as needed, using the row-exact GEMV reduction order
and GDP snapshots for rollback. Target and MTP KV caches share the
paged pool; retained prefix pages are reference-counted and copy-on-write when
a slot diverges.

## Validation evidence

Run on a Strix Halo `gfx1151` host (125 GiB unified memory, TheRock ROCm
libraries, 2026-12-18) against the pinned snapshot above:

- `pytest tests/test_unit_nemochonk.py tests/test_unit_nemochonk_mistral_parity.py
  tests/test_gpu_nemochonk.py tests/test_gpu_w8a16_rowtile4.py`: 122 passed
  (spec, loader, tokenizer, reference, MXFP4/E4M3 quantization, FP8
  indexer/KV/MTP paths, GDP, sparse indexer, MXFP4 grouped and sorted experts,
  paged `KVLiveSpans` sparse MQA/indexer, shared prefix pages and copy-on-write,
  MTP, batched draft/verify across slots, device argmax/hidden handoff, adaptive
  depth, small-row rowtile dispatch and bitwise parity, greedy AR device path,
  exact verification and snapshot restore, W8 trunk exact verification and
  default/strict profile selection, sparse-boundary reference parity and
  context-limit refusal, per-slot batched segments at capacity 2 and 8,
  batched-versus-serial resident AR/MTP generation and radix prefix reuse).
  `tests/test_gpu_w8a16_rowtile4.py` covers bitwise rowtile8/16 versus one-row
  lowp and wide-tile row bounds.
- Drafting on 2026-12-29 (`gfx1151`): a lone request drafts up to five tokens by the
  head's own probability and copies up to seven where text repeats. Since 2026-12-30
  several requests share one pass of eight rows, and the server drafts for requests
  that do not ask while at most three slots are occupied. Served alone: Nano 49.4 -> 66.2
  tok/s, ternary Flash 15.6 -> 28.4
  ([measurements](../../benchmarks/experiments/2026-12-29-nemochonk-unasked-drafts-w8Jd5TnGq3Ra.md),
  [how it works](../reference/DRAFTING.md)).
- Sketched LM head (2027-01-01, `gfx1100`): greedy passes of up to 16 rows find their
  tokens from two signs per weight and the exact products of the few tokens that can win
  ([how it works](../KERNELS.md#screened-output-head)). It replaced the 5-bit table of the
  next entry, and takes 277 MB instead of 553. `strict` reads the whole head. W7900, four chat
  prompts: 107.4 -> 119.0 tok/s and with MTP 155.2 -> 168.7 with the whole card,
  86.9 -> 94.2 and 110.6 -> 115.8 with 23.6 GiB of it, and the same tokens
  ([measurements](../../benchmarks/experiments/2027-01-01-nemochonk-sketched-head-ROXo8dHR2CNv.md)).
  The MTP head drafts from the same sketch. That is no faster, but needs 432 MiB less than its
  4-bit copy of the head
  ([measurements](../../benchmarks/experiments/2027-01-01-nemochonk-sketched-drafts-hCUJ304Mr6aY.md)).
  Sampled requests use it too. W7900, four chat prompts at temperature 0.7: 88.8 -> 123.7 tok/s and
  with MTP 118.0 -> 167.7 with the whole card, 73.3 -> 97.2 and 90.1 -> 117.4 with 23.6 GiB of it,
  and the same tokens. Requests for logprobs still read the whole head
  ([measurements](../../benchmarks/experiments/2027-01-01-nemochonk-sketched-draws-6B2bKMM8o8g8.md)).
- Shared rollback states (2027-01-01, `gfx1100`): all slots share the recurrent states of the last
  verification pass. With eight slots this frees 1.5 GiB for experts. On 23.6 GiB of a W7900, four
  chat prompts went from 93.5 to 96.9 tok/s and with MTP from 116.2 to 124.2
  ([measurements](../../benchmarks/experiments/2027-01-01-nemochonk-shared-snapshots-9KtRcKVKTRwp.md)).
- Second expert matrix without the columns of zeros (2027-01-01, `gfx1100`): the activation leaves
  about one hidden value in seven, and passes of up to 64 rows now load only the columns of those,
  as the CPU did before. W7900, four chat prompts: 118.9 -> 124.2 tok/s and with MTP 168.1 -> 185.5
  with the whole card, 96.5 -> 98.0 and about 127 -> 130 with 23.6 GiB of it, and the same tokens
  ([measurements](../../benchmarks/experiments/2027-01-01-nemochonk-sparse-second-matrix-a9eEcZFgwx1z.md)).
- Exact LM-head screening (`acc186435`, replaced on 2027-01-01): greedy target verification and
  resident AR/MTP argmax screen all vocabulary rows with a per-row signed Q8
  coarse table and residual radius, then rescore survivors with the exact BF16
  head. Winner values and argmax match the full BF16 head bitwise for rows 1-8
  and zero-hidden ties; rows above 8 fall back to full logits. Same-host
  `scripts/nemochonk_bench.py --prefill-lengths 512,1024,4096 --decode-tokens
  24 --mtp-depths 1,2,3 --mtp-adaptive --repeats 3`: AR 0.939 -> 0.881 s
  (25.55 -> 27.24 tok/s), MTP depth 1 28.85 -> 30.77 tok/s, depth 2 27.35 ->
  29.15, depth 3 26.31 -> 27.17, adaptive 28.06 -> 29.12; token IDs identical.
- Sparse/dense MQA prefill WMMA (`gfx1151`, pinned snapshot): direct parity
  against strict flash for dense and sparse paths with shuffled paged KV, a
  non-zero prefix position, a non-multiple-of-16 top-k, `-1` padding and an
  all-masked row (`tests/test_gpu_nemochonk.py`, `max_abs <= 0.02`,
  `mean_abs <= 2e-4`). Real-checkpoint stage profile at a 4096-token prompt:
  attention 720.54 -> 134.99 ms and total wall 5210.56 -> 4612.78 ms.
  `scripts/nemochonk_bench.py --prefill-lengths 512,1024,4096 --repeats 3`
  medians: 512 650.3 -> 635.4 ms (787.3 -> 805.8 tok/s), 1024 1174.4 ->
  1127.3 ms (872.0 -> 908.4 tok/s), 4096 5316.0 -> 4698.8 ms (770.5 ->
  871.7 tok/s, -11.6%). Quality/retrieval gate rerun over the full gold and
  long-retrieval corpora (strict BF16 reference vs W8/FP8 default): PASS,
  combined ΔNLL -0.00176 over 3,267 tokens (limits +0.005 mean / +0.02
  category), retrieval 16/16 on both arms, top-1 agreement 0.9783
  (diagnostic).
- W8A16 four-row operator gate (`tests/test_gpu_w8a16_rowtile4.py`): rows
  1-4 match the one-row lowp kernel bitwise on ragged and aligned shapes and
  stay within the BF16-operand relative-L2 bound (`<= 8e-3`) against the
  float64 dequantized reference.
- Load path (`gfx1151`, pinned host): weights load dropped from 65.9 s to
  35.2 s with page cache dropped (cold) and from 35.2 s to 7.8 s warm, using a
  double-buffered pinned staging reader with `pread`/async H2D, file-order
  expert upload, and 16-thread W8 quantization (2.7 s). Full `LLM` load warm
  measured 10.3 s including runner construction.
- Long-context qualification (real checkpoint, default W8/FP8 path):
  prefill/decode at 2047/2048/2049/4096/8180 tokens dispatched dense flash
  attention only through position 2048 and sparse attention from 2049; sparse
  index rows at 2049/4096/8180 had `min(2048, row+1)` sorted unique valid
  indices in range with `-1` padding. Repeated 2049 prefill was bitwise
  identical, and dense chunk 512 versus 300 at 2048 was bitwise identical.
  At 8180 prompt + 12 decode tokens reached exactly 8192 and the next token
  raised `positions 8192..8192 exceed context 8192`. Product `LLM.generate`
  AR and MTP matched at 2049 and 4096 tokens. FP8 auto and `off` produced the
  same top-1 and 8-token greedy continuations at every tested length; prefill
  was 194-237 tok/s (2047-2049), 210 tok/s (4096), and 219 tok/s (8180)
  before the prefill optimization stack; after the combined W8/FP8 WMMA stack
  real-checkpoint prefill medians are 635.4 ms at 512 tokens (805.8 tok/s),
  1127.3 ms at 1024 (908.4 tok/s), and 4698.8 ms at 4096 (871.7 tok/s);
  single-token decode was 22.0/21.8/21.8/20.8/19.1 tok/s. Runner workspace
  plus state grew from 467 MB at 2048 to 482/512/572 MB at 4096/8192/16384;
  FP8 off used 553 MB at 8192 (40.6 MB more). Cross-chunk arithmetic paths
  (dense flash versus sparse flash with padding, and W8 rows 1-4 versus BF16
  rows 5+) change logits numerically; the production path uses fixed 512-row
  chunks and quality/retrieval gates pass.
  Very-long-generation qualification on the real checkpoint: 3000 greedy
  tokens from a 20-token prompt at context 8192 matched AR and depth-3 MTP
  token-for-token; AR 126.68 s (23.68 tok/s), MTP 72.23 s (41.53 tok/s, 81.9%
  draft acceptance, 868 target forwards). Scheduler prefill chunk sizes
  512/300/256/128 produced bitwise-identical prefill root logits (max diff
  0.0), identical device call schedules and identical 4-token greedy outputs
  for 2048- and 4096-token prompts (512 vs 300 for 8184 tokens) at context
  8192. Paged KV pool pressure at the minimum legal pool (512 pages at 8192,
  1024 at 16384; page size 16) evicted a retained 512-token prefix entry on
  full-context prefill, left zero free pages at full occupancy and freed all
  pages on reset.
- W8 trunk model-quality likelihood check against BF16 strict on the pinned
  snapshot: over the committed 10-item `quality-gate-gold-v1` corpus (3176
  gold tokens), mean NLL was 0.81718 versus 0.81551, ΔNLL +0.00168 (limit
  +0.005); category deltas were code -0.00026, general_en +0.00381,
  general_ja +0.00073, mixed_ja_en +0.00774 (limit +0.02). The four-item
  long-retrieval suite (91 gold tokens, prompts 6,553-14,150 tokens) scored
  16/16 correct answers on both arms with ΔNLL -0.00003; combined ΔNLL over
  3,267 tokens was +0.00163 and top-1 agreement was 98.56% (diagnostic).
- Committed 18-prompt task battery (10 `mtpbench-code-general-ja` prompts plus
  8 `gdn-prefill-category-heldouts` prompts), exact rendered chat token ids,
  greedy generation: on the current combined stack, code items with natural
  EOS and a 1024/1536-token cap scored 5/6 on W8 production and 4/6 on BF16
  strict (compile plus pytest or script assertions;
  `heldout_code_interval_schedule` did not complete on either arm and strict
  `code_merge_intervals` emitted a failing test assertion), and non-code items
  at 128 tokens passed language/script presence checks 11/12 on both arms
  (`heldout_general_ja_speculative` stayed in English reasoning). Combined
  task-battery result was 16/18 production versus 15/18 strict, with no W8
  regression against strict.
- Retained production quality-gate artifact:
  `benchmarks/results/2026-12-18-nemochonk-quality-gate.json`, produced by
  `uv run python scripts/nemochonk_quality_gate.py --model <snapshot>
  --repeats 1 --max-sequence-length 20480` on `gfx1151` (704 s). Gold NLL was
  0.81551 strict versus 0.81718 W8 default over 3,176 tokens; combined over
  3,267 tokens ΔNLL was +0.00163 (limits +0.005 mean / +0.02 category), with
  16/16 retrieval on both arms and 98.56% top-1 agreement (diagnostic). All
  four structured-output/tool-schema probes returned named refusals:
  `json_object` close forcing, grammar-constrained decoding, tool-call
  constraints and tool-call rendering; those refusals were superseded by the
  structured-output/tool-calling qualification above, while the artifact is
  retained unchanged as the historical quality-gate record. The candidate arm
  ran one repeat, so determinism was not independently re-run.
- Same-host external comparator baseline is unavailable: `llama-cli`,
  `llama-server`, `vllm` and `gufo` binaries are not installed, no
  `vllm`/`llama_cpp`/`gufo` Python module is present, and the local
  `~/llama.cpp` and `~/gufo-src` trees contain no NemoChonk / Mistral Large 5
  support. The throughput table above is therefore the hipEngine bring-up
  baseline, not a cross-engine result.
- BF16 strict real-checkpoint greedy generation: prompt `"The capital of
  France is"`, 24 tokens, `temperature=0.0`, `top_p=1.0`, `ignore_eos=True`
  produced `" Paris. The capital of Germany is Berlin. The capital of Italy is
  Rome. The capital of Spain is Madrid. The"` on both AR and MTP, with
  identical token ids.
- Real-checkpoint sampled generation (`temperature=0.8`, `top_p=0.95`,
  `seed=123`, 16 tokens) also matched AR and MTP token-for-token.
- Chat rendering exercised with the real tokenizer:
  `<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]...[/INST]`.
  The model produced a sensible `[THINK]` response to a short arithmetic
  prompt.
- BF16 strict real-checkpoint FP8 vs BF16 comparison (pinned snapshot, gfx1151, shared
  host): 24-token greedy AR and MTP token ids and text were identical. Median
  24-token AR was 1.341 s (FP8) against 1.338 s (BF16), and MTP 1.008 s against
  1.005 s. Teacher-forced mean NLL over three fixed continuations was
  0.4758/0.4909 (capital), 0.5812/0.5862 (code), and 1.2038/1.1975 (long) for
  FP8/BF16; top-1 agreed on every scored logit row. At 2560-token context,
  prefill was 10.97 s against 10.92 s, 8-token AR 11.38 s against 11.35 s, and
  MTP 11.46 s against 11.42 s, with identical generated ids and MTP acceptance
  stats. FP8 halves trunk KV cache bytes.
- Greedy MTP now keeps target/MTP hidden rows and verification logits on the
  device, uses a split GPU argmax kernel, batches the all-accepted last-draft
  and bonus MTP update into one forward, and adapts candidate depth between 3
  and 1 from recent acceptance. Fixed depth 3 on the 24-token greedy run
  improved from 1.008 s (23.8 tok/s) to 0.972 s (24.7 tok/s), with identical
  ids. On 16-token greedy prompts, adaptive depth matched fixed depth 3 when
  acceptance was high (capital 0.761 s against 0.761 s; sky 0.847 s against
  0.847 s) and improved over depth 3 when acceptance was low (code 0.957 s
  against 1.036 s; story 0.961 s against 1.039 s). Greedy AR and MTP now also
  use device argmax for requests whose only blocker is `stop_token_ids`.
- Small-row BF16 projections (5-24 rows) use 8/16-row rowtile kernels whose
  outputs are bitwise equal to the four-row chunks, while 17-24 row short-K
  shapes and 25+ row prefill select the 64- or 128-column WMMA tile by geometry.
  Against `60dda91bd` on the same host, real prefill 5/24/64/128 tokens changed
  from 104.5/316.3/595.1/767.9 ms to 95.9/252.2/570.8/758.8 ms; 512-token
  prefill was flat (2133.4 to 2137.5 ms). Greedy AR improved from 1.341 s
  (17.9 tok/s) to 1.322 s (18.2 tok/s), and MTP depth 3 from 0.971 s to
  0.963 s (24.9 tok/s), with identical token ids.
- Product path exercised through `hipengine.LLM(snapshot,
  max_sequence_length=4096)`: `LLM.generate(...)` returned the continuation
  above and `LLM.generate(..., SamplingParams(..., speculative_mtp=True))`
  took the model-owned MTP route (`nemochonk_device_prefill_then_decode`).
- Resident-session prefix checkpoints reuse the full resident GDP/KV state at
  512-token prefill chunk boundaries.
  On the real checkpoint, a 519-token prompt sharing 512 cached tokens
  reproduced the fresh prefill's 2 greedy token ids and text exactly while
  reusing 512 tokens; cached prefill was 0.152 s against 2.261 s fresh on
  `gfx1151`. The tiny GPU fixture verifies bitwise checkpoint restore and
  session reuse, including a mismatched-prefix miss.
- Batched AR resident serving on `gfx1151` (real checkpoint, W8/FP8 default,
  64-token prompts, 32 decode tokens, context 4096, persistent generator):
  per-slot state matched single-row device decode within 2e-5, and chunked
  scheduler prefill matched serial W8/BF16 route selection regardless of
  prefill chunk size. In the latest single-run measurement after paged KV,
  aggregate AR decode was 26.99 tok/s at capacity 1, 41.28 at capacity 2
  (1.53x), 62.74 at capacity 4 (2.32x) and 81.26 at capacity 8 (3.01x);
  per-row decode was 26.99 / 20.64 / 15.69 / 10.16 tok/s. The earlier
  median-of-three pre-paged baseline was 27.10 / 40.49 / 59.68 / 76.57 tok/s,
  so capacity 1 was flat and single-run capacity 4/8 were higher. The
  four-row F32-output tile removed the slow generic multirow LM/router GEMV
  (four-row LM head 25.0 to 7.7 ms), and the eight-row F32-output tile plus W8
  rowtile8 raised capacity-8 aggregate decode from 71.05 to 76.57 tok/s. W8
  rowtile8/16 and F32 rowtile8 are decode-batch routes: multi-token prefill
  rows above four keep the BF16 trunk and generic multirow order, preserving
  serial prefill outputs. Prefill remained sequential per request
  (0.57 / 1.14 / 2.29 / 4.57 s for the 1/2/4/8-prompt batches). The tiny GPU
  fixture covers batched versus serial greedy and sampled outputs, capacity
  declaration bounds, eight-slot W8 decode parity and native prefix-checkpoint
  reuse across scheduler prefill chunks.
- `KVLiveSpans` paged sparse MQA qualification on `gfx1151` (real checkpoint,
  W8/FP8 default): target and MTP KV/indexer writes, indexer scoring and
  dense/sparse attention use paged block tables over a shared physical pool;
  per-slot segments matched single-row decode and the flat reference, and the
  tiny GPU fixture covers shared prefix page refcounts, copy-on-write after a
  divergent slot, pool-pressure eviction and retained-prefix reuse. A 520-token
  prompt through the resident scheduler prefilled fresh in 2.241 s and reused
  512 tokens in 0.139 s on a second identical request (16.1x), with identical
  greedy token ids and text. The same 520-token prompt through the speculative
  path prefilled fresh in 2.343 s and reused 512 tokens in 0.158 s (14.8x)
  with identical greedy output; MTP prefix entries store the target hidden
  prefix rows and MTP KV pages/position, so reused speculative prefill only
  processes the suffix plus root token (tiny-fixture MTP forward tokens fell
  from 520 to 9, with a divergent suffix exercising shared-page copy-on-write
  and preserving the retained entry). Paged storage did not regress the
  64-token throughput baseline (AR 0.940 s, fixed-depth-3 MTP 0.911 s,
  adaptive MTP 0.854 s).
- Batched MTP qualification on `gfx1151` (real checkpoint, W8/FP8 default,
  per-request MTP state slots and paged KV): batched draft, batched all-accepted
  update and batched target verification matched AR token-for-token across
  capacities 1-8 and variable candidate budgets. Target verification uses the
  sorted MXFP4 expert path for exact batches of eight or more tokens (a
  real-checkpoint 32-row exact-verify batch matched grouped logits bitwise,
  max abs diff 0.0), 16-row chunks of the W8 dense linear for exact batches
  above sixteen rows, and the F32-output rowtile8 LM head; on the real
  checkpoint the four-row verify pass was 77.5 ms. With 64-token prompts and
  32 decode tokens (all drafts accepted), aggregate decode measured 53.1 tok/s
  at capacity 1, 73.2 at capacity 2, 90.2 at capacity 4 and 96.7 at capacity 8
  (AR: 27.0 / 41.3 / 63.1 / 80.8 tok/s). The adaptive depth policy
  (`562491219`) uses a width-aware acceptance window (three cycles at widths
  1-2, one cycle at width 3+), thresholds 0.68/0.70/0.90/1.0, a depth-1 lock
  after a wide-batch downshift, one depth for the whole resident batch, depth 1
  at full eight-row capacity, and only starts a new resident cycle after every
  speculative row drained its pending tokens. On the 24-token greedy
  single-request bench, adaptive MTP improved from 0.8243 s (29.12 tok/s) to
  0.7789 s (30.81 tok/s), token-identical to AR and matching fixed depth 1
  (0.7814 s, 30.71 tok/s) while keeping depth 3 for high-acceptance prompts.
  Paired same-process A/B against the old controller (both synchronized)
  measured distinct-prompt width-3 52.1 -> 55.9 tok/s, width-4 60.7 -> 61.9,
  and width-8 68.6 -> 70.4 tok/s. The retained
  `benchmarks/results/2026-12-19-nemochonk-mtp-policy-evidence.json`
  (produced by `scripts/nemochonk_mtp_serving_evidence.py`) measures widths
  1-8 for both all-accepted and distinct-prompt cases: adaptive MTP was
  1.10-1.71x AR on all-accepted prompts and 0.89-1.04x AR on mixed-acceptance
  distinct prompts at widths 3-8 (widths 3/4/8 1.04/1.00/1.00x; widths 5-7
  0.89-0.92x; width 8 measured 73.7 vs 73.6 tok/s at 94.0% acceptance, versus
  60.0 vs 74.5 tok/s in the 2026-12-18 artifact). At that point drafting
  required an explicit request. Radix prefix reuse works for speculative rows as well:
  AR-only entries are skipped when no hidden prefix exists, and a speculative
  entry replaces/extends the prefix with hidden rows and MTP KV for later MTP
  requests. Capacity-8 resident MTP edge coverage now includes sampled and
  processed-argmax modes (temperature/top-p/top-k/min-p and repetition,
  presence and frequency penalties/suppression), stop token/EOS termination,
  context-boundary prompts and over-limit refusal, forced draft rejection with
  per-slot GDP rollback, and eight concurrent rows sharing a 512-token prefix
  with divergent suffixes. The real-checkpoint edge smoke
  (`scripts/nemochonk_mtp_edge_smoke.py`) passed eight concurrent mixed-mode
  rows with token-for-token AR parity.
- HTTP serving qualification on `gfx1151` with `hipengine serve
  --max-context-tokens 2048` (eager load, default startup chat and MTP smoke):
  `/health`, `/v1/models`, non-streaming and streaming
  `/v1/chat/completions`, greedy and sampled explicit `speculative_mtp`
  requests, and two concurrent requests all succeeded. Explicit MTP responses
  publish reconciled `specdec2_mtp2` accounting (`used: true`; the 8-token
  greedy smoke drafted 6, accepted 5 in 2 cycles, with 7 MTP / 1 AR output
  tokens and 87.5% MTP coverage). Buffered MTP streaming emits one content
  chunk and completes. Startup timing was 12.64 s total (7.96 s warmup, 0.17 s
  chat smoke, 2.74 s MTP smoke). That qualification ran at capacity one, so
  concurrent requests serialized. A stateful HTTP session with `session.id`
  reused 512 tokens on its second turn (`prompt_tokens` 616 -> 623,
  `cached_tokens` 0 -> 512).
- Batched HTTP serving qualification on `gfx1151` with `hipengine serve
  --max-context-tokens 1024 --prefix-cache radix` at
  `--max-active-requests 4` and `--max-active-requests 8` (eager load, startup
  scratch probe at width 4 and width 8, startup chat and MTP smokes):
  `/v1/models`, non-streaming and streaming `/v1/chat/completions`, four and
  eight concurrent chat requests respectively, concurrent explicit
  `speculative_mtp` requests at width 8 (token-for-token equal to AR), and a
  sampled explicit MTP request all succeeded; startup took 12.92 s at width 4
  and 13.00 s at width 8. The startup scratch probe validates width and context
  against the fixed resident slots; `/v1/models` reports
  `implemented_nemochonk_mtp_bf16_batched_chain` with candidate budget 3 and
  the static eligibility ceiling at eight rows. A stateful HTTP session reused
  512 tokens on its second turn (`prompt_tokens` 562, `cached_tokens` 512),
  and the radix cache also reuses matching prefixes without a session key. A
  repeated 548-token explicit MTP request reused 512 tokens (2.801 s to
  0.650 s, identical output; `cached_tokens` 512).
- Stop-string, logprobs and refusal qualification on `gfx1151` with
  `hipengine serve --max-context-tokens 1024 --max-active-requests 4
  --prefix-cache radix`: a non-streaming completion stopped at
  `" Paris is a city"` with `text=" Paris."` and `finish_reason="stop"`, and
  streaming suppressed the stop suffix; completion `logprobs=3` and chat
  `logprobs=true` with `top_logprobs=3` returned token and alternative
  logprobs in both non-streaming and streaming responses; `n=2` streaming
  emitted interleaved choices; tools, `response_format=json_object`, hard
  thinking caps and explicit-MTP logprobs returned named HTTP 400
  `unsupported_parameter` refusals.
- Pixtral vision qualification on `gfx1151` against the pinned snapshot:
  `tests/test_unit_nemochonk_multimodal.py`,
  `tests/test_integration_nemochonk_server_vision.py` and the tiny GPU
  reference/tiny-generator vision cases passed; a real 64x64 solid-red PNG
  through `/v1/chat/completions` returned `content="Red"` with
  `reasoning_content`, `multimodal=true`, 38 prompt / 19 completion tokens and
  `finish_reason="stop"` (28.29 s including lazy model and vision-runner
  startup). The vision tower and projector are loaded lazily on the first
  image request; `count_multimodal_tokens` expands the image grid without
  loading the tower.
- Structured-output and tool-calling qualification on `gfx1151` against the
  pinned snapshot: real chat requests returned clean `reasoning_content` and
  visible content; `response_format=json_schema` produced `{"result": 7}` and
  `response_format=json_object` produced `{"answer": 4}` with `finish_reason
  ="stop"`; `tools` with `tool_choice=required`, `auto`, a specific function
  and `parallel_tool_calls=false` emitted parsed `lookup` tool calls with
  `{"key": "A"}` / `{"key": "B"}`; a multi-turn assistant tool call plus tool
  result produced the answer `"The lookup for key **A** returned **42**."`;
  streaming chat emitted reasoning, content and tool-call deltas;
  `guided_choice=["apple","banana"]` returned `apple` and
  `guided_regex="[a-z]+"` returned `abc`; `/v1/completions` with
  `guided_json` returned `{"result": 7}`. The Mistral grammar references
  `[TOOL_CALLS]`/`[ARGS]`/`[THINK]`/`[/THINK]` by numeric token id, allows
  the optional `[THINK]...[/THINK]` prefix the checkpoint emits even when
  prompt thinking is disabled, and rejects malformed or truncated arguments.
  AR grammar requests route to the resident AR path; speculative MTP refuses
  grammar and JSON close forcing by name.
- Longer-context sanity check on `gfx1151` against the pinned snapshot with
  `max_sequence_length=32768`: a 16,380-token prompt generated 4 greedy tokens
  in 74.329 s and a 32,764-token prompt generated 4 greedy tokens in
  82.525 s (both `finish_reason="length"`, finite token ids); a 32,765-token
  prompt plus 4 generated tokens was refused with `prompt of 32765 tokens plus
  4 generated tokens exceeds the 32768-token context`. The 16K and 32K runs
  used token-id prompts to isolate context handling rather than prose quality.

### Measured throughput

For current release-workload rates, see the [Strix Halo release measurements](../../benchmarks/README.md#strix-halo-release-measurements)
and the [runs with MTP](../../benchmarks/results/2026-12-31-gfx1151-mtp/README.md).
With one resident slot the scheduler processes up to 16,384 prompt tokens per
chunk. With more slots it keeps 512-token chunks so requests can take turns.

On a W7900 with 14 of 28 expert banks spilled, `dd642f974d` decodes at 100
tok/s plain and 123 tok/s with MTP depth 1, over the
[18 prompts and settings of the Radeon campaign](../campaigns/RADEON-ENGINE-OPTIMIZATION.md#original-nemochonk-nano-95b-a7b-preview).

On W7900 48 GB on 2027-01-01, the current release workload (512 input / 129
output, one resident slot, 4K context, prefix cache off, three visits per
category) measured a median decode of 96.5 tok/s plain and 237.2 tok/s with
MTP default policy, with 106-110 of 112 drafts accepted per category and
greedy token IDs identical to the AR release rows. Offload no longer pins the
default MTP policy to depth 1: it keeps the default confidence depth (up to 7
copied drafts), and an adaptive controller drops to 1 if acceptance falls. At 32,768
prompt tokens with MTP, 8192-token device prefill calls measured 1843.7 tok/s
versus 1193.2 at 2048-token calls, with 0.57 GiB free after the MTP workspace
and a 33,024-token context; AR at 8192-token calls measured 2027.6 tok/s. With
the expert budget capped to 12 GiB (the 24 GB card shape), code/general_en
measured 34.1 tok/s AR and 40.5 tok/s MTP adaptive, still AR-identical; host
expert reads bound that shape. This was before the CPU computed missing experts
([current numbers](#open-limits)).

On Radeon 8060S on 2026-12-31 (release workload at `499e72122`, the rest at `1cd290564`):

| Workload | Rate |
| --- | ---: |
| Release workload, 512 input / 129 output | 1450.9 tok/s prefill, 52.7 tok/s decode |
| 24-token bench prefill, 512 / 4096 / 16384 tokens | 1816.4 / 2576.6 / 2666.5 tok/s |
| 24-token bench AR decode | 51.71 tok/s |
| MTP depth 1 / 2 / 3 / adaptive | 68.27 / 68.74 / 66.98 / 68.17 tok/s |

The [24-token benchmark](../../benchmarks/results/2026-12-31-gfx1151-mtp/nemochonk-bench.json)
times the whole request after load, not just decode, with prompt
`"The capital of France is"`, 24 greedy outputs and median of three runs. All
MTP arms matched AR token IDs. The [production quality gate](../../benchmarks/results/2026-12-21-nemochonk-quality-gate-v0101.json)
passed with ΔNLL +0.00393 nats/token and 16/16 retrieval.

On 2026-12-27 the gate ran again on its extended corpus of 52 texts
([report](../../benchmarks/results/2026-12-27-gfx1151-nemochonk-quality-52-texts.json)):
0.0009 ± 0.0045 nats/token worse than `strict` overall, 16/16 retrieval.
Japanese is 0.0111 ± 0.0067 worse, a small loss beyond rounding, within the
limit of 0.02. The residual reads and writes now move eight values per thread,
which gives [0.8% more prompt speed and 1.0% more decode](../../benchmarks/results/2026-12-27-gfx1151-nemochonk-residual-vectors.json)
on the 8060S: 1,453 and 52.6 tok/s at 512 tokens. The Japanese loss
[was there before](../../benchmarks/results/2026-12-27-gfx1151-nemochonk-quality-52-texts-before.json).

Historical 2026-12-19 [short MTP check](../../benchmarks/results/2026-12-19-nemochonk-mtp-final-bench.json)
for comparison:

| Path (W8 trunk default, 24 tokens) | Time (24 tokens) | Rate |
| --- | ---: | ---: |
| Autoregressive | 0.882 s | 27.2 tok/s |
| Speculative MTP (depth 1) | 0.745 s | 32.2 tok/s |
| Speculative MTP (depth 2) | 0.778 s | 30.9 tok/s |
| Speculative MTP (depth 3) | 0.821 s | 29.2 tok/s |
| Speculative MTP (adaptive depth) | 0.729 s | 32.9 tok/s |

Batched AR and MTP decode were measured through `SubmitPollTextGenerator`
with a persistent generator, 64-token prompts and 32 generated tokens
(`max_tokens=33` minus `max_tokens=1` prefill, context 4096). The table is the
latest single run after paged KV; MTP rows use adaptive depth with all drafts
accepted on this repeated prompt:

| Resident capacity | AR prefill (s) | AR decode 32 steps (s) | AR aggregate | AR per-row | MTP prefill (s) | MTP decode 32 steps (s) | MTP aggregate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.572 | 1.186 | 26.99 tok/s | 26.99 tok/s | 0.598 | 0.603 | 53.07 tok/s |
| 2 | 1.140 | 1.550 | 41.28 tok/s | 20.64 tok/s | 1.191 | 0.875 | 73.17 tok/s |
| 4 | 2.293 | 2.040 | 62.74 tok/s | 15.69 tok/s | 2.385 | 1.419 | 90.21 tok/s |
| 8 | 4.572 | 3.150 | 81.26 tok/s | 10.16 tok/s | 4.767 | 2.647 | 96.71 tok/s |

The table's prefill column predates multi-request prefill batching (sequential
per request in the resident runner). With batching, the runner packs resident
rows whose next scheduler chunks fit one 512-token device prefill call and
keeps longer rows one per work item to preserve TTFT. Same-host A/B on eight
distinct 64-token prompts with 32 decode tokens (median of two runs):
serial vs packed prefill/TTFT was AR 4.605 vs 2.182 s and MTP 4.809 vs
2.398 s; full run was AR 8.049 vs 5.656 s and MTP 9.083 vs 6.794 s. Decode
aggregate was unchanged within noise (AR 74.33 vs 73.70 tok/s, MTP 59.89 vs
58.23 tok/s) and AR/MTP outputs were token-identical between arms. For eight
512-token prompts the dynamic packing policy kept one row per work item
(AR prefill 17.111 vs 17.063 s, MTP 17.585 vs 17.574 s; outputs identical).
Decode gains come from sharing dense projection and LM-head weight reads;
routed expert banks, GDP recurrence and per-slot attention still scale with the
number of active rows. With eight distinct 64-token prompts (same 32 decode
tokens), adaptive MTP accepted 179 of 213 drafts (84.0%) and measured 59.8
tok/s aggregate decode against 74.3 tok/s AR on the same host.

Historical prefill comparison, before the 2,048-token policy (W8 trunk +
FP8 indexer/KV + WMMA routed experts,
dense/router/GDP/attention and 1024-token single-request chunks), measured on
`gfx1151` with `scripts/nemochonk_bench.py --prefill-lengths 512,1024,4096
--repeats 3` on the pinned snapshot:

| Prompt tokens | Prefill median | Rate |
| ---: | ---: | ---: |
| 512 | 635.4 ms | 805.8 tok/s |
| 1024 | 1127.3 ms | 908.4 tok/s |
| 4096 | 4698.8 ms | 871.7 tok/s |

Against the loop's starting 512-token baseline of 2.125 s (240.9 tok/s), the
combined stack is 3.34x faster; 4096 tokens was 5764.8 ms before the 1024-token
chunk policy and 5316.0 ms before WMMA attention. On the same bench run, AR
decode was 0.881 s (27.2 tok/s), MTP depth 1 was 0.781 s (30.7 tok/s), MTP
depth 3 was 0.887 s (27.1 tok/s), and adaptive MTP was 0.779 s (30.8 tok/s),
all token-identical to AR. The exact LM-head screen (`acc186435`) lowered the
greedy single-token head from 7.51 ms full BF16 to 5.05 ms coarse screening
plus exact rescore in a standalone row-1 measurement, and cut the AR median
from 0.939 s to 0.881 s in the bench A/B. The adaptive MTP policy
(`562491219`) cut adaptive MTP from 0.824 s (29.1 tok/s) to 0.779 s
(30.8 tok/s) on the same 24-token bench.

Exact-row W8 rowtile verification (`386c17b61`) specialized the two-, three-
and four-row target verification tiles for MTP: same-host bench A/B moved
adaptive MTP from 0.7720 s (31.09 tok/s) to 0.7288 s (32.93 tok/s, +5.9%),
depth 1 from 31.01 to 32.20 tok/s, depth 2 from 29.24 to 30.83, and depth 3
from 27.27 to 29.22, with identical AR/MTP token IDs; the two-row verification
stage event sum fell from 633.89 to 601.73 ms over 14 cycles. The final
24-token bench after the rowtile and fallback units is
`benchmarks/results/2026-12-19-nemochonk-mtp-final-bench.json`: AR 0.8815 s
(27.23 tok/s), depth 1 0.7454 s (32.20), depth 2 0.7780 s (30.85), depth 3
0.8207 s (29.24), adaptive 0.7286 s (32.94), all token-identical to AR.

Adaptive AR fallback (`ee9b41c65`) handles wide mixed-acceptance resident
batches: when a width 4-7 row's depth-1 acceptance stays below 90% for two
cycles, the shared cycle takes one target-only step and hands the row to the
plain AR decode path. Serving evidence
(`benchmarks/results/2026-12-19-nemochonk-mtp-ar-fallback.json`) measured
distinct-prompt width 4/5/6/7 MTP/AR ratios improving from
0.938/0.917/0.916/0.891 to 0.967/0.972/0.967/0.957 (64.5/62.9/66.7/69.2
aggregate tok/s) while all-accepted width 4-7 results stayed at
1.185/1.124/1.138/1.038; widths 1-3 and 8 keep the prior policy. The telemetry
block reports `ar_output_tokens_in_cycles`, `first_fallback_position` and
`ar_step_reason_counts`. A request can now resume drafting when at most two
slots remain occupied. The head catches up without running the target again.
`mtp_output_tokens` counts tokens delivered from verified cycles before
and after a pause, not the intervening plain tokens.

Canonical llama.cpp-compatible `scripts/mtp-bench.py` prompt-suite results
(`--mode server`, 9 prompts, `max_tokens=192`, context 8192, explicit
`speculative_mtp`, capacity 1, default radix prefix cache) were refreshed on
`b32440dd1` in `benchmarks/results/2026-12-22-nemochonk-mtp-bench-full-mtp.json`
and `...-ar.json`. MTP generated 1,529 tokens in 28.59 s (**53.47 tok/s**)
versus AR 1,529 tokens in 34.62 s (**44.16 tok/s**, 1.21x), accepting 909 of
1,825 drafts (49.81%); every prompt was faster under MTP (1.02x-1.44x), and AR
and MTP token IDs match per prompt. Outputs differ from the earlier
`2026-12-19-nemochonk-mtp-bench-full-{ar,mtp}.json` run (1,551 tokens, AR
26.81 tok/s, MTP 32.62 tok/s), which is retained as history.

Since 2026-12-29 the draft head's probabilities choose the depth of a lone request, one
to five drafts instead of three. On `gfx1151`, six prompts of 128 tokens each
(`scripts/bench_nemochonk_flash.py`, context 8192): 49.46 tok/s plain, 59.74 with
three drafts, 62.77 with the default, same tokens.

Rejected MTP policy experiments (recorded in `benchmarks/EXPERIMENTS.md`):
draft-confidence gating from the fused W8 draft head's top-1 logit, which is no probability (mixed
prompt A/B slightly slower overall, 29.12 to 28.94 tok/s); context-length-only
depth thresholds (4K-32K probes showed no monotonic rule; acceptance path
dominates); and depth 4-5 or tree speculation (depth 4-5 slower than depth 3
and failed capital token parity beyond the checkpoint-declared depth 3; tree
verification needs tree-mask attention/indexer and rollback support not
present in the NemoChonk path).

Before the W8 trunk route, the same host measured 1.321 s AR (18.2 tok/s) and
0.799 s adaptive MTP (30.1 tok/s) with the draft-only W8 LM head. The W8 trunk
run produced a different greedy continuation on this prompt
(` Paris. Paris is a city in the north of France. It is the largest city in
France and the capital of the` instead of the BF16 ` Paris. The capital of
Germany is Berlin...`); MTP matched AR token-for-token at every tested depth.
On four greedy 24-token prompts, W8 trunk AR measured 22.4-25.5 tok/s and
adaptive MTP 24.9-31.7 tok/s (1.10x-1.35x over AR); the capital prompt's lower
MTP acceptance on the changed continuation explains its lower absolute MTP
rate. With the staged loader, W8 model weights load in 35.2 s cold and 7.8 s
warm (2.7 s quantization), versus 65.9 s cold and 35.2 s warm before the load
changes. FP8 versus BF16 indexer/KV remained within 0.3% on decode and 0.7% on
2560-token prefill.

Supporting measurements from the same host:

| Measurement | Result |
| --- | --- |
| Single-token decode, sum of GPU kernel event spans | 55.2 ms |
| Largest decode stages | `gdp_in_proj` 17.5 ms, BF16 LM head 7.5 ms, grouped MXFP4 expert-down 4.1 ms, shared expert down 4.1 ms, shared expert up 3.7 ms, grouped MXFP4 expert-up 2.5 ms, GDP recurrence 2.7 ms |
| Prompt prefill, 5 / 24 / 64 tokens | 95.9 / 252.2 / 570.8 ms |
| Four-row exact verification batch (all logits, hidden, GDP snapshots) | 77.5 ms |

HIP graph capture was evaluated and rejected on speed: the 24-token AR run is
99.87% GPU-busy (1.7 ms total event-to-wall gap) and MTP depth 3 is 99.58%
GPU-busy (4.2 ms gap), below graph launch plus retarget overhead. Single-token
id uploads, hidden-row copies and GDP snapshot restores use stream-ordered
async copies; sampled and greedy decode remain launched per step.

A single token reads roughly 9 GB of active weights: BF16 GDP projections
(~3.9 GB), BF16 LM head (1.61 GB), shared experts (~1.4 GB), selected MXFP4
experts and scales (~0.94 GB), attention/dense FFN/router (~1.2 GB). The
measured kernel sum is near the host's streaming-bandwidth floor; the main
remaining kernel gaps are the grouped MXFP4 expert kernels and the small
elementwise/normalization glue.

## Open limits

- **Vision scope.** Pixtral vision runs on `gfx1151` and `gfx1100` for images in any chat
  message, together with streaming, tools, grammar, logprobs, sessions and
  explicit MTP, whose draft head reads the image rows too. Continuation
  handles and remote image URLs are not supported. Vision weights are loaded
  with the first image. Real-checkpoint vision quality is sanity-qualified with
  a solid-red image; broader visual benchmarks remain open.
- **Backend coverage.** The original safetensors text decoder and MTP head
  run on `hip_gfx1151` and `hip_gfx1100`. The ternary GGUF generator is
  registered only on `hip_gfx1151`. For a W7900, start with
  `LLM(path, backend="hip_gfx1100", max_sequence_length=8192)`. When the
  expert banks exceed the device budget, the loader keeps the trunk, shared
  experts, draft head and early routed layers on the GPU. Later banks use
  pinned system RAM and share one pool of GPU slots for recently used
  experts. Batches of up to 64 tokens leave the other experts to the CPU
  (AVX2), which gives the same bits as the GPU. While decoding, the hottest of
  them move into the pool in the background. In longer prompts the CPU takes the
  experts with the fewest rows, and the others are copied into the pool once,
  beside the computation. That choice depends on the prompt and on what the CPU and
  the link need for an expert, which is measured while the model loads, so a repeated
  prompt gives the same bits. With fixed costs of a 16-core host, a prompt of 2048
  tokens read at 1044 tok/s on 4 cores and 562 on 2, with measured ones at 1651 and 1442
  ([measurements](../../benchmarks/experiments/2027-01-01-nemochonk-measured-split-JsSDHPmTx7el.md)). The profile with exact arithmetic copies them all.
  Most of the workspace of long prompts lies in slots of the pool, which hold
  experts again while decoding. A prompt empties only the slots it needs. Limited to 12 GiB of experts on a W7900 with a
  PCIe 4.0 x8 link and a Ryzen 9 5950X (23 of 28 banks in RAM, the shape of a
  24 GB card), four chat prompts decode at 97 tok/s, and at 125 tok/s with
  MTP. With every missing expert copied first it was 48.8 and 44.3. On the whole
  card, with 11 banks in RAM, they decode at 119 and 168 tok/s. Since the second
  expert matrix skips zeros and the routes are sent faster, it is 100 and 132
  tok/s at 24 GB, and 126 and 187 on the whole card. Prompts of
  512, 2048 and 8192 tokens read at 1101, 2338 and 3902 tok/s, before 326, 831
  and 1587, and a chat prompt takes 0.15 s, before 0.64 s.
  The banks in RAM are not locked there. When memory is short, Linux swaps or moves
  them, and the driver stops the GPU meanwhile. Generation then pauses, for about
  ten seconds if 2.4 GB of banks are swapped out at once, and goes on with the same
  tokens. Keep a few GB free beside the banks for steady speed. They are allocated
  before the checkpoint is read, which took loading at 24 GB from 79-111 s to 55 s
  ([measurements](../../benchmarks/experiments/2027-01-01-nemochonk-banks-swapped-out-cc10DaRUNeCg.md)).
  When an allocation for vision, MTP workspace or a later runner runs out of
  device memory, the loader moves one hot expert bank to pinned host memory on
  demand and adds it to that shared promotion pool; this needs no reserve for
  text-only loads. On a W7900 with MTP, one bank was reclaimed on demand: the
  first 896x896 image request took 1.76 s and the first 1540x1540 request took
  5.19 s. Repeating the identical images took 0.19 s and 0.15 s; those repeats
  can be served by the RecentImages cache and bypass encoding, so they are not
  encoder timings. 32-token plain/MTP text after an image took 0.32/0.29 s.
  Offload caps each prefill call at 8192 tokens, not the context length.
  With a packed router, the scheduler groups short prompts by projection
  width and verifies up to eight token rows at once. Wider groups changed
  sampled output in `scripts/nemochonk_mtp_edge_smoke.py` on the W7900.
- **MTP depth and tree scope.** The checkpoint declares a single-layer MTP
  head with depth 3. By default two requests can draft up to three tokens
  each. Three or more drafting together propose one token each. As the
  group shrinks, the next check can go deeper. An explicit candidate budget
  pins the depth. A lone request can reach five when the head is confident.
  Tree speculation is not implemented. It would require tree masks for
  attention and the indexer, plus per-branch rollback.
- **Resident capacity up to eight.** The scheduler-owned runner keeps one
  GDP state slot and paged `KVLiveSpans` block table per active request (up to
  eight, default capacity eight; `max_active_requests` /
  `declare_serving_capacity` selects 1-8) and batches AR and MTP decode rows
  with W8 rowtile4/8/16 and F32-output rowtile4/8 projection tiles. Target and
  MTP KV caches share a paged pool with copy-on-write pages; retained
  512-token prefix entries are shared across slots and sessions for AR and MTP
  requests. MTP prefix reuse restores target state, the last target hidden row
  and MTP KV pages/position, so the drafter resumes from the shared prefix.
  Multi-token stop sequences and AR logprobs/top_logprobs are supported in
  resident serial and batched paths, including streaming logprob chunks;
  speculative MTP refuses logprobs with a named `NotImplementedError`.
  Controlled multi-row streaming is supported through the resident service
  (`/v1/hipengine/capabilities` reports `live_many_chunks.available=true`).
  Compact DMS is refused at `LLM` construction with named
  `NotImplementedError`/`ValueError` ("no DMS sidecar implementation" /
  "no compact DMS serving adapter"). Grammar-constrained decoding, Mistral
  tool-call rendering/parsing and `json_object`/root-object schema close
  forcing are supported on the AR resident and serial paths (grammar and close
  forcing are refused with speculative MTP); the legacy XML
  `tool_call_constraint`, forced-token queues, forced sequence completion and
  thinking budgets remain refused with named `NotImplementedError`s by request
  validation (HTTP 400 `unsupported_parameter`).
- **Context qualification.** The resident context defaults to
  `min(max_position_embeddings, 32768)`; the earlier default of 8192 was exercised at the 2047/2048/2049
  dense-to-sparse boundary, 4096, 8180+12 to the 8192 limit, and long-retrieval
  prompts up to 14,150 tokens with explicit 16,384 context, plus real-checkpoint
  16K and 32K prompt sanity runs at 32,768 context (4 greedy tokens each;
  32,768 overflow refused). Boundary,
  dispatch, sparse-index validity, product AR/MTP parity, memory scaling,
  3000-token AR/MTP generation, scheduler chunk-size equivalence, and paged
  pool pressure/eviction at 8192 and 16384 are validated. Multi-request
  prefill batching (short chunks packed into one device call, long chunks
  one row per work item) is validated with serial-vs-packed token parity and
  selected-logits/segment-hidden parity. Long-context
  sampled MTP, generation beyond 3000 tokens, and capacity-8 simultaneous
  full-context pool saturation remain unmeasured; paged pressure was measured
  with one active slot against the minimum legal pool.
- **MTP admission.** Explicit requests are admitted by the model capability
  declaration on `gfx1151` (`bf16` KV, FP8 indexer per checkpoint, up to eight
  rows, depth ≤3, greedy and sampled modes). Greedy MTP uses the
  device-resident batched draft/verify path and adaptive depth;
  sampled/processed-argmax MTP keeps host logits for its sampler. On `gfx1151`,
  Nano drafts greedy requests automatically with up to two occupied slots.
  Wider groups can be slower than plain decoding. The limit for
  [ternary Flash](MODEL-NEMOCHONK-FLASH.md) is four. Explicit HTTP batches
  can use all resident slots. See [MTP serving](../MTP-SERVING.md).
  MTP is a single-layer sequential drafter; sampled and processed-argmax MTP is covered
  by capacity-8 tiny-fixture tests and the short-generation real-checkpoint
  edge smoke, while long-context sampled MTP remains unmeasured.
- **Quality and comparison gates.** Gold-text NLL, long-retrieval and the
  committed 18-prompt task battery pass with no W8 regression against strict
  (current combined stack: production 16/18 with code 5/6 and non-code 11/12;
  strict 15/18 with code 4/6 and non-code 11/12). The retained historical
  quality-gate artifact
  `benchmarks/results/2026-12-18-nemochonk-quality-gate.json` records strict
  0.81551 versus W8 0.81718 gold NLL, combined ΔNLL +0.00163 over 3,267
  tokens, 16/16 retrieval on both arms, and historical named refusals for the
  structured-output/tool-schema probes; constrained JSON, guided formats and
  Mistral tool calls are now implemented and real-checkpoint qualified above.
  The current combined stack quality/retrieval rerun
  (`benchmarks/results/2026-12-21-nemochonk-quality-gate-q8q5.json`) passed on
  clean tree `c3716c46f` with combined ΔNLL +0.00393 over 3,267 tokens (limit
  +0.005), category deltas within limits (max +0.01280, limit +0.02), 16/16
  retrieval on both arms, 0.9590 top-1 agreement (diagnostic), and all
  structured-output/tool-schema request/render wiring probes passing. The prior
  `benchmarks/results/2026-12-21-nemochonk-quality-gate.json` artifact records
  the earlier Q6 screen + BF16 gate build at +0.00474.
  No installed llama.cpp, Gufo or vLLM engine
  supports the snapshot on this host, so the measured throughput numbers above
  are a hipEngine bring-up baseline, not a published cross-engine result.
- **HTTP serve qualification.** HTTP serving is qualified on `gfx1151` for
  non-streaming, streaming, explicit MTP (including buffered streaming and
  eight concurrent requests), stateful and keyless radix prefix reuse,
  four/eight concurrent AR requests through the batched resident runner,
  multi-token stop strings, AR logprobs/top_logprobs, `n=2` live-many
  streaming, structured outputs, tool calling and images. Named HTTP 400
  refusals cover thinking budgets, the legacy XML tool-call constraint and
  speculative-MTP logprobs.

## Usage

```python
from hipengine import LLM, SamplingParams

llm = LLM("/path/to/NemoChonk-Nano-95B-A7B-Preview", max_sequence_length=4096)
params = SamplingParams(max_tokens=24, temperature=0.0, top_p=1.0, ignore_eos=True)

text = llm.generate(["The capital of France is"], params)[0]
mtp_text = llm.generate(
    ["The capital of France is"],
    SamplingParams(max_tokens=24, temperature=0.0, top_p=1.0, ignore_eos=True, speculative_mtp=True),
)[0]
```

Model loading is lazy and takes about 35 s cold or 8-10 s warm for the 59.8 GB
checkpoint on the validated host (about 2.7 s of the warm load is W8 trunk
quantization); the first `LLM.generate()` call pays that cost. Direct
generator construction with `execution_profile="strict"` keeps the BF16 trunk
for debugging and bisection.
