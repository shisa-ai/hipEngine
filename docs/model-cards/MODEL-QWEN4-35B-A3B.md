---
status: current
owns: Qwen4-35B-A3B GGUF files, text generation, MTP and measured coverage on gfx1100 and gfx1151.
---
# Qwen4-35B-A3B on hipEngine

Qwen4-35B-A3B text generation runs through `hipengine.LLM` and `hipengine serve`
on `hip_gfx1151` and `hip_gfx1100`. The default `production` profile uses the
same prefill routes as `fast` on both backends. On `hip_gfx1100`, production
also keeps its dedicated Q5_K verifier and MTP scheduling choices.

Qwen4 shares the `qwen4exp` GGUF architecture with Qwen3.8-Flash-Next at a
second declared geometry (40 layers, hidden size 2048, 256 experts with 8
routed, 32 gated-delta value heads). The loader matches a header against the
declared geometries, and the same residency planner and runner serve both.

## Artifact

Unsloth `UD-Q4_K_XL` from `unsloth/Qwen4-35B-A3B-GGUF` (revision `baa46a43`):

- shard 1: every weight except the n-gram table; merged tensors
  (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`); Q4_K / Q5_K gate and
  up experts, Q6_K / Q5_K down experts, Q8_0 dense weights, IQ4_NL token
  embedding, Q6_K output head
- shard 2: the n-gram table only (`per_layer_token_embd.weight`, IQ4_NL)
- optional: a Q8 MTP head or a matching DFlash2 GGUF
- optional: `mmproj-BF16.gguf`, the vision encoder, for [images](#images)

A drafter in the repository's `MTP` folder, beside the target, or in a nearby folder
named after `MTP` or `DFlash` is loaded without options. To choose one, pass its file as
`draft_model` to `LLM` or `--draft-model` to `hipengine serve`. A request uses the drafter with
`SamplingParams(speculative_mtp=True)` or `"speculative": true`.

On `gfx1151`, the server can draft automatically for greedy and sampled requests,
including tool calls and JSON schemas. When requests run together, the scheduler
chooses which ones to draft on each pass. Send `"speculative": false` to opt out.
On `gfx1100`, greedy and processed-argmax requests also draft automatically when
the output horizon can repay the measured draft prefill cost; sampled requests
draft only when they ask. Direct Python calls on either backend require
`SamplingParams(speculative_mtp=True)` to draft. Muse Glimmer uses a different
provider (`dflash`).

Measured on the W7900 (UD-Q4_K_XL, Q8 MTP head, prefix cache off) priming the draft adds
about 23 us per prompt token, while MTP decode saves about 4.5 ms per output token. The
server therefore decodes an unasked-for gfx1100 request plainly when `max_tokens` is too
short to repay that prefill: 16 output tokens after a 4,096-token prompt, 64 after 16,384,
and 128 after 32,768. Drafting won at 32, 128 and 256 outputs after 4,096-token prompts
(1.04x, 1.46x, 1.66x wall-time ratios), and at 128 outputs after 16,384 (1.11x); after
32,768 it was level at 128 outputs (0.99x). Explicit requests always draft.

On `gfx1151` DFlash2 is loaded first where both files are there; on `gfx1100` the head is.
On a Radeon 8060S (`gfx1151`) with UD-Q4_K_XL, DFlash2 decodes 12 % faster than the head on
short prompts, 5 to 8 % faster behind 1,000 to 3,000 tokens and as fast behind 8,000. It sees
only the last 2,048 tokens, so answers about a document of 4,000 tokens or more decode 7 to
11 % slower, although they start sooner. For those, pass the head as `draft_model`
([measurements](../../benchmarks/experiments/2026-12-29-qwen4-drafter-crossover-Hn2vC8sYpD4m.md)).

Auto selection resolves this artifact to the plan key
`gguf_qwen4_35b_a3b_ud_q4_k_xl` from its geometry (the hidden size of
`token_embd.weight`), not from a tensor-inventory digest. Another Qwen4-35B-A3B
quantization gets the same plans; the routes' dispatch guards decide which
tensor types they cover.

## Getting started

Pass the directory containing both target shards. The second holds embeddings,
not the optional draft head. Let the loader choose the quantization from the model.

```bash
hipengine serve --model /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL \
  --served-model-name qwen4
```

With a compatible Q8 head beside the model, greedy and processed-argmax requests draft
automatically on both gfx1151 and gfx1100; pass `--speculative-mtp-serving off` or
`SamplingParams(speculative_mtp=False)` to decode plainly. The
[W7900 comparison](../../worklog/entries/20261217T125006.234054Z-lhl-qwen4-w7900-5fd09d.md)
found shorter decode times with automatic draft depth, but some outputs
differed from ordinary generation. On the [8060S workload](../../benchmarks/results/2026-12-12-gfx1151-qwen4-35b-mtp-economics.json)
the extra draft work cost more time overall than it saved.

On Strix Halo, single-slot production and fast decoding reuse a whole-step
GPU command graph. A new graph needs at least 96 remaining transitions in
the current attention mode. Short requests can reuse a graph but otherwise
stay on segmented execution. Set `HIPENGINE_SUBMISSION_TRANSPORT=hipgraph`
to use segmented execution. This does not enable the W7900 split-attention
kernel or change the MTP verifier. See the [8060S results](../../benchmarks/README.md#strix-halo-release-measurements).

### Memory and context

The loader picks the prefill chunk, the K/V storage and, when no context is
named, the context from free device memory. K/V is BF16 while the context fits
and `int8_per_token_head` when it does not: 260 bytes per head and token
instead of 512. Pass `kv_storage="bf16"` or `"int8_per_token_head"` to fix it.
A drafter that you name is always counted, and the load fails if it does not
fit. One found beside the model is left out when there is no room.
`context_admission` on the generator records the choice.

For the full 262,144 tokens on a 24 GB card, use `UD-IQ3_XXS`:

```bash
hipengine serve --model /models/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS --max-context-tokens 262144
```

This takes one request slot and INT8 K/V, with room for DFlash2 (`--draft-model`).
[Speed, quality and the gap to Caldera](../../benchmarks/results/2026-12-27-gfx1100-qwen4-iq3-xxs/README.md).

## What was exercised

Measured on an AMD Radeon 8060S (gfx1151, Strix Halo) with 120 GiB of unified
memory.

- `hipengine.LLM(...).generate()`, greedy, 14 raw prompts (prose, code, CJK,
  one 223-token prompt) of 64 tokens each: 896 tokens, identical with no
  profile requested and with `execution_profile="strict"`.
- `hipengine serve`: `/v1/chat/completions` with the artifact's embedded chat
  template, with `reasoning_effort` low, high, and off. Startup took 8.4 s
  (7.1 s of it resident preparation) and the server held 27.4 GiB at a
  4,096-token context.

## Images

With `--vision-model mmproj-BF16.gguf`, images can be part of
[any message](../API.md#images-and-videos-with-qwen4-35b-and-flash-next), also in tool
results. Time from the request to the first token on the Radeon 8060S, 2026-12-31, one
request, a new picture each time, median of five:

| Picture | Prompt tokens | hipEngine | llama.cpp 533fce6, HIP |
| --- | --- | --- | --- |
| 256x256 | 64 + text | 0.19 s | 0.27 s |
| 512x512 | 256 + text | 0.29 s | 0.42 s |
| 1024x1024 | 1,024 + text | 0.82 s | 1.23 s |
| 1920x1080 | 2,040 + text | 1.68 s | 2.62 s |

Both engines read the same file and answered five questions about shapes and text alike,
except for the case of two letters. The encoder's rows are within 0.4% of an FP32
calculation. It takes 0.04, 0.09, 0.39 and 0.89 s of these times. Text that other requests are streaming meanwhile pauses for up to 0.35 s.

Drafts work as for text. With DFlash2 and one request, tokens per second with and without
drafts were 235 and 65 for a page written from its screenshot, 159 and 65 for a table as
JSON, and 96 and 64 for a description.

## Reasoning controls

The embedded Qwen4 template accepts `low`, `high`, and `xhigh`, plus off via
`enable_thinking=false`; its default is `high`. Standard names resolve by
nearest native level: `minimal`/`low`→`low`, `medium`→`high` (reported),
`high`→`high`, and `xhigh`/`max`→`xhigh`. Off aliases pre-close the template
without passing an effort. Effort-derived thinking-budget defaults apply; the
generator declares thinking-budget support. See
[Reasoning controls](../reference/REASONING-CONTROLS.md).

## Arithmetic

Strict is the reference. It uses exact grouped Q5_K/Q6_K expert projections,
exact sparse attention on eligible 256-token pages in prefill, and ordered
sparse attention in request-owned single-sequence decode. The shared serving
batch has its own decode attention path.

Production uses routed F16 experts, the F16 router, wide Q8 projections and
row-split recurrence. The wide Q8 projections, the fused residual mixers and
the 16-head WMMA attention for dense and sparse windows start at 9 rows of the
current chunk. Until 2026-12-30 they started at 257, 257 and 512, so that 256
tokens took longer than 512
([measurements](../../benchmarks/experiments/2026-12-30-qwen4-short-prompt-pieces-Ymdc3AAIG6vT.md)). On gfx1100,
single-slot AR and narrow sparse verification (1–8 rows) use partitioned FP32
softmax with 256-token pages and selection strides of 128–4,096. Sparse AR
keeps the ordered score reduction. Other short chunks retain the reference path.
Dense BF16 and F32 projections use F16 WMMA from 64 rows, at input widths
that are a multiple of 32 and 16 or more outputs. Before 2026-12-27 only the
per-layer embedding and indexer projections did, from 512 rows. On the 8060S
the wider use raises prompt speed at 384 and 500 tokens from
[1,463 and 1,567](../../benchmarks/results/2026-12-27-gfx1151-qwen4-35b-short-prompts.json)
to 1,689 and 1,849 tok/s, and changes nothing from 512. It was held back until
then because two mixed Japanese and English texts of the quality gate were
0.0282 nats/token worse; on 16 such texts production is now 0.0012 ± 0.0101
better than `strict`.

The following measurements predate the wide attention and projection
promotion. Measured 2026-12-11 on the 8060S
(canonical AR fixture, compact capture, three measured runs per case and one
warmup; production columns from the same-session A/B):

| Case | Strict prefill tok/s | Production prefill tok/s | Strict decode tok/s | Production decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| code, 512 | 506 | 1,746 | 45.2 | 46.9 |
| general_en, 1,024 | 505 | 1,852 | 42.6 | 44.3 |
| code, 4,096 | 480 | 1,772 | 44.1 | 46.3 |
| mixed_ja_en, 4,096 | 488 | 1,775 | 44.1 | 46.3 |

That earlier production plan passed the model-quality gate
(`scripts/quality_gate.py`,
`benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-dense-f16.json`):
mean ΔNLL +0.0009 nats/token, retrieval 16/16, two repeats bit-identical, and
the largest category is mixed_ja_en +0.0185 against the 0.02 limit. Rolling
back the GDN rowsplit prefill instead also passes the gate but costs about 62%
of prefill, so the production plan keeps it. `batch_invariant` has no plan and
is refused.

The plan of 2026-12-27 passes the gate on its extended corpus of 52 texts
([report](../../benchmarks/results/2026-12-27-gfx1151-qwen4-35b-f16-dense-quality.json),
Radeon 8060S): 0.0016 ± 0.0041 nats/token worse than `strict` overall and
0.0070 ± 0.0136 in the worst category, Japanese. That category needs more texts
to rule out a loss above 0.02. Retrieval is 16/16. Against the plan
[without the F16 dense projections](../../benchmarks/results/2026-12-27-gfx1151-qwen4-35b-quality-52-texts.json)
the difference is 0.0005 ± 0.0021, no more than rounding.

The Loom compiler has been part of a default install since v0.13.0. With its kernels on the
8060S the model passes the gate at 0.0013 ± 0.0039 worse than `strict`
([report](../../benchmarks/results/2026-12-28-gfx1151-qwen4-35b-loom-quality-52-texts.json)).
On 48 texts with prompts of 816 to 1,258 tokens, long enough to use them, it is
0.0001 ± 0.0037 better
([report](../../benchmarks/results/2026-12-28-gfx1151-qwen4-35b-loom-quality-long-history.json)).

On a W7900 `UD-IQ3_XXS` passes with BF16 and INT8 K/V, at 0.0025 and 0.0028 worse
than `strict` ([reports](../../benchmarks/results/2026-12-27-gfx1100-qwen4-quality-52-texts/README.md)).
`UD-Q4_K_XL` is 0.0054 ± 0.0040 worse, just over the limit of 0.005. The FP16
unpacking of dense weights for short prompts causes the difference to `gfx1151`. It
stays on by a lead decision of 2026-12-27: prompts of 24 to 128 tokens are read 2 to 3
times as fast, and a more precise version scored the same.

Passing `quant="gguf_ud_q4_k_xl"` (the Qwen3.8-Flash-Next layout) for a Qwen4
file is refused: that plan was certified on another geometry's shapes.

## Comparison with llama.cpp

Reference: llama.cpp `59b716523` on CPU, same GGUF shards. Teacher-forced
log-probabilities over each engine's greedy continuation of the same 14
prompts, with Qwen3.8-Flash-Next as the control:

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- |
| Positions | 896 | 869 |
| Top-1 agreement | 95.4% | 96.3% |
| Median / mean abs. log-probability difference | 0.0075 / 0.061 | 0.0018 / 0.043 |
| Positions where llama.cpp's top-1 leads hipEngine's by over 0.3 | 16 (1.8%) | 13 (1.5%) |

The two models show the same profile, so the differences are a property of the
engine pairing rather than of the Qwen4 support. The remaining gap is not
diagnosed. For three chat-formatted prompts (effort low, high, off), the greedy
continuation text is the same in both engines up to the end-of-turn token.

The [Radeon 8060S throughput comparison](../../benchmarks/README.md#qwen4-35b-a3b-ud-q4_k_xl--radeon-8060s-desktop) measures the strict path against llama.cpp HIP on the same shards. The timings are diagnostic; the runs did not establish cross-engine output equivalence. The current same-host engine set (Ciru, Loom, Gufo, Crucible, Halogen, FastAsFuck, libosmos, llama.cpp) and the speed plan are in the [Qwen4 campaign](../campaigns/QWEN4-35B-A3B-CAMPAIGN.md).

## Coverage limits

- The [current production prefill check](../../worklog/entries/20261217T192415.715028Z-lhl-qwen4-prefill-d72f8d.md)
  passed on the 8060S. The W7900 runs above used an earlier build; the new
  wide projections have registry tests there, not a new model-quality run.
- Images were checked with drawings, rendered text and a drawn web page, not with a visual
  benchmark. Most of these checks ran on the 8060S; on the W7900 the seven tests of the
  encoder and of image prompts passed.
- The [8060S concurrency test](../../benchmarks/results/2026-12-12-gfx1151-qwen4-35b-concurrency-wave.json)
  covered two, four and eight requests, not sixteen.
