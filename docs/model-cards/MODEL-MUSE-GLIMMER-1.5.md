---
status: current
owns: Muse Glimmer 1.5 30B GGUF support: ATEM chat, reasoning controls, vision, prefix reuse, and measured coverage.
---
# Muse Glimmer 1.5

Muse Glimmer 1.5 30B runs through `hipengine.LLM` and `hipengine serve` from
its GGUF artifact with the embedded chat template rendered directly. See the
[server setup](../API.md#muse-glimmer-15) for launch and vision commands. With
the projector loaded, [any message can hold images](../API.md#images-in-a-conversation).

## DFlash on gfx1100 and gfx1151

DFlash can check its drafts with INT8 activations. `production`, the default,
and `fast` do so on both GPUs, except that gfx1100 `production` checks requests
that sample or use penalties with the arithmetic of ordinary decode. `strict`
always keeps that exact arithmetic. Attach a matching `draft_model` with
`speculative_provider="dflash"` and call `LLM.generate_speculative_detailed`.
Look for `muse_glimmer_dflash_uniform_int8` in
`telemetry.decode_state.execution_path`. For a plain decoding control,
set `speculative_mtp_serving="off"` and omit both draft arguments when
constructing `LLM`. Otherwise the loader can find a drafter beside the target.

**INT8 verification can change greedy output** from that of strict and ordinary
decode. It quantizes activations for projections whose Q4_K scales and minimums
are uniform within each block. The verifier, prefill and ordinary decode share
one copy of each weight. Only the prompt remains reusable after INT8
verification. Ordinary generation keeps its usual target arithmetic. If no
target projection qualifies, DFlash uses exact verification and reports the
reason in `telemetry.diagnostics['verify_fallback']`.

**Drafted requests that sample or use penalties** choose their verifier on their
own. With INT8 checks, every token is drawn from the target's INT8 logits with
the request's own seed, so a seed can give other text than without drafts.
gfx1151 `production` and `fast` on both GPUs do this. gfx1100 `production` and
`strict` draw from the exact logits. These requests check chains, not trees.

**Several requests** run at once: four by default, and up to eight with
`--max-active-requests`. Each has its own K/V rows (53 KB per token of context)
and, with DFlash, its own draft cache. They divide the sixteen rows of one
draft pass and one INT8 check, so each drafts a chain of up to seven tokens for
two requests, three for four and one for eight. Without drafts, every request
gets the bits that it gets alone. On Strix Halo one, two, four and eight code
requests reach 46, 67, 91 and 94 tok/s with drafts and 15, 26, 42 and 62
without ([single runs](../../benchmarks/experiments/2027-01-01-glimmer-shared-checks-tloiKQfzYuXR.md)).
SoloSpec still serves one request at a time. A request that finds no memory for
its conversation waits for the others.

With a matching DFlash2 selector and automatic depth, the INT8 verifier can
check a 16-row tree. Setting `speculative_candidate_budget` instead fixes the
depth and disables branching. See the
[W7900 comparison](../campaigns/GFX1100-GLIMMER-CITRI.md) and the promotion
gate record below it.

The INT8 tree starts on a HIP graph. After 256 launches of that graph,
hipEngine tries to replay it as a retained GPU command buffer (`pm4`). This
keeps the setup cost off short sessions. A successful switch keeps one queue
across attention mode changes. On gfx1151, ordinary decode can share that
queue without skipping the tree warmup. Chains still use HIP. Check per-request
launch counts and any fallback in `telemetry.diagnostics['verify_graph']`.
Set `HIPENGINE_SUBMISSION_TRANSPORT=hipgraph` to keep HIP replay.

### gfx1151 production gate

INT8 checks became the gfx1151 `production` default on 2027-01-01, for greedy
and sampled requests. The gate ran the `fast` plan of `931b96c3c`, which selects
the same verifier, on a Radeon 8060S with the UD-Q4_K_XL target and the
Q4_K_M DFlash2 drafter.

- **Likelihood against `strict`:** mean ΔNLL -0.0023 ± 0.0025 over 10,335 tokens
  in 52 texts (limit 0.005). The worst category, mixed Japanese and English, is
  +0.0034 (limit 0.02). Retrieval 16/16 for both, three identical repeats.
- **Task battery** (`scripts/model_evals.py`, low reasoning, one request at a
  time, drafts on, prefix cache off). Sampling used temperature 0.7, top-p 0.95
  and seed 1. No task lost more than its limit of one item:

| Requests | Checks | Tools | Code | Math | Instructions | All | Output tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | INT8 | 73/76 | 38/40 | 69/72 | 51/56 | 231/244 | 38.1 |
| Greedy | `strict` | 74/76 | 38/40 | 68/72 | 49/56 | 229/244 | 18.4 |
| Sampled | INT8 | 75/76 | 38/40 | 68/72 | 52/56 | 233/244 | 32.7 |
| Sampled | `strict` | 74/76 | 38/40 | 69/72 | 50/56 | 231/244 | 17.3 |

The rates cover whole requests, prompts included, and are not release benchmarks.
gfx1100 passed the same gate with [greedy requests](../campaigns/GFX1100-GLIMMER-CITRI.md#production-promotion-gate)
only.

## SoloSpec: drafting without a draft model

With a [SoloSpec](https://nvlabs.github.io/SoloSpec/) adapter the target drafts for
itself. The adapter is a 224 MiB LoRA that works on mask rows only. Each pass
holds 16 rows: up to seven check a small tree of earlier drafts, and nine mask
rows draft the next positions. The checking rows see neither the adapter nor the
mask rows, so the target alone chooses every token.

Pass the adapter GGUF as `draft_model`. The loader recognizes an adapter by its
metadata and selects the `solospec` provider. SoloSpec is only worth its rows with
the INT8 verifier, so `strict` refuses the adapter when loading and names the
profiles to use. The INT8 notes above apply: output can differ from ordinary
decode. gfx1100 `production` has no INT8 checks for sampled requests, so SoloSpec
does not draft those there.

**Use DFlash2 for speed and SoloSpec to save memory.** Measured on 2026-12-31 on a
Radeon 8060S laptop (gfx1151) with `UD-Q4_K_XL`, ten chat prompts from
`mtpbench-code-general-ja.jsonl`, greedy, one request at a time, in one session.
Memory is the process's GPU memory after the run at a 2,048-token context.

| Drafter | Profile | Output | Decode tok/s | Tokens per pass | GPU memory |
| --- | --- | ---: | ---: | ---: | ---: |
| none | `fast` | 32 | 12.7 | 1 | 16.21 GiB |
| SoloSpec | `fast` | 256 | 27.7 | 2.28 | 14.94 GiB |
| DFlash2 | `fast` | 256 | 46.8 | 4.43 | 16.47 GiB |
| DFlash2, exact checks | `production` then | 128 | 23.6 | 3.94 | 18.22 GiB |

SoloSpec and DFlash2 wrote the same tokens in `fast` on all ten prompts. The run
without a drafter needs more memory than SoloSpec because its weights use a
larger layout that is faster for single tokens.

Sampled requests rank the same way. At temperature 0.7 and top-p 0.95 SoloSpec made
27.4 tok/s over 128 tokens. DFlash2 made 47.2 over 96 on 2027-01-01, in another
session, once it checked sampled drafts with INT8 too.

Checked rows give the same logits as INT8 passes of one row, which
`tests/test_live_muse_glimmer_solospec.py` compares bit for bit. SoloSpec therefore
relies on the [gate](#gfx1151-production-gate) of that verifier. It has not run the
task battery itself.

The opening of an answer is the easiest part to draft, so short outputs flatter
SoloSpec: over the first 32 tokens it kept about 4 per pass, after 64 about 2.3.
Compare drafters only at the same output length. The adapter's drafts limit the
speed, not the kernels: a pass takes 82 ms against about 75 ms for one plain step.

Look for `muse_glimmer_solospec_uniform_int8` in
`telemetry.decode_state.execution_path`. Setting `speculative_candidate_budget`
changes how many tokens a pass checks (6 by default). Every token more is a
mask row less.

## Reasoning controls

The embedded template reads `reasoning_effort` (also bound as
`reasoning_strength`) and accepts only `low`, `medium`, `high`, and `xhigh`,
with strengths 8, 32, 256, and 512. The template default is `xhigh`. There is
no reasoning-off mode: off aliases, `enable_thinking=false`, and
`thinking.type=disabled` return HTTP 400 naming the field, as do unknown
values. `minimal` resolves to `low`; `max` resolves to `xhigh`; numeric
strength strings such as `"8"` resolve to their named level. A system or
developer message containing `reasoning strength:` suppresses the
request-level line (template rule).

Thinking budgets are unsupported on this generator; explicit budget fields
return a parameter-specific HTTP 400. Resolved-level reporting and reasoning
usage follow [Reasoning controls](../reference/REASONING-CONTROLS.md).

Real-weight probes on `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (gfx1151,
greedy) showed `Reasoning strength: 0.` still reasons like `low`, and blocking
the `=self` header removed reasoning but broke tool calling. The campaign
record is [REASONING-CONTROLS.md](../campaigns/REASONING-CONTROLS.md#muse-15-probes).
