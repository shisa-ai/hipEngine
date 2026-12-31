---
status: current
owns: Muse Glimmer 1.5 30B GGUF support: ATEM chat, reasoning controls, vision, prefix reuse, and measured coverage.
---
# Muse Glimmer 1.5

Muse Glimmer 1.5 30B runs through `hipengine.LLM` and `hipengine serve` from
its GGUF artifact with the embedded chat template rendered directly. See the
[server setup](../API.md#muse-glimmer-15) for launch and vision commands. With
the projector loaded, [any message can hold images](../API.md#images-in-a-conversation).

## Greedy DFlash on gfx1100 and gfx1151

Greedy DFlash can check its drafts with INT8 activations. `production`, the
default, does so on gfx1100. On gfx1151 it checks them with the arithmetic of
ordinary decode, and `execution_profile="fast"` selects the INT8 verifier.
`strict` always keeps the exact arithmetic. Attach a matching `draft_model` with
`speculative_provider="dflash"` and call `LLM.generate_speculative_detailed`.
Look for `muse_glimmer_dflash_uniform_int8` in
`telemetry.decode_state.execution_path`. For a plain decoding control,
set `speculative_mtp_serving="off"` and omit both draft arguments when
constructing `LLM`. Otherwise the loader can find a drafter beside the target.

**INT8 verification can change greedy output** from that of strict and ordinary
decode. It quantizes activations for projections whose Q4_K scales and minimums
are uniform within each block. The verifier, prefill and ordinary decode share
one copy of each weight. Only the prompt remains reusable after INT8
verification. Ordinary generation, sampling and logit processing keep their
usual target arithmetic. If no target projection qualifies, DFlash uses exact
verification and reports the reason in `telemetry.diagnostics['verify_fallback']`.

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

## SoloSpec: drafting without a draft model

With a [SoloSpec](https://nvlabs.github.io/SoloSpec/) adapter the target drafts for
itself. The adapter is a 224 MiB LoRA that works on mask rows only. Each pass
holds 16 rows: up to seven check a small tree of earlier drafts, and nine mask
rows draft the next positions. The checking rows see neither the adapter nor the
mask rows, so the target alone chooses every token.

Pass the adapter GGUF as `draft_model` with `execution_profile="fast"`. The
loader recognizes an adapter by its metadata and selects the `solospec` provider.
SoloSpec is only worth its rows with the INT8 verifier. On gfx1151 `production`
checks drafts exactly, so it refuses the adapter when loading and names the
profile to use. The same INT8 note as above applies: greedy output can differ
from ordinary decode. Unlike DFlash, SoloSpec also uses that verifier for
sampled requests, which draw from its logits.

**Use DFlash2 for greedy speed and SoloSpec to save memory.** Measured on 2026-12-31 on a
Radeon 8060S laptop (gfx1151) with `UD-Q4_K_XL`, ten chat prompts from
`mtpbench-code-general-ja.jsonl`, greedy, one request at a time, in one session.
Memory is the process's GPU memory after the run at a 2,048-token context.

| Drafter | Profile | Output | Decode tok/s | Tokens per pass | GPU memory |
| --- | --- | ---: | ---: | ---: | ---: |
| none | `fast` | 32 | 12.7 | 1 | 16.21 GiB |
| SoloSpec | `fast` | 256 | 27.7 | 2.28 | 14.94 GiB |
| DFlash2 | `fast` | 256 | 46.8 | 4.43 | 16.47 GiB |
| DFlash2 | `production` | 128 | 23.6 | 3.94 | 18.22 GiB |

SoloSpec and DFlash2 wrote the same tokens in `fast` on all ten prompts. The run
without a drafter needs more memory than SoloSpec because its weights use a
larger layout that is faster for single tokens.

Sampled requests turn this around. At temperature 0.7 and top-p 0.95, over 128
tokens in `fast`, SoloSpec made 27.4 tok/s and DFlash2 21.3, because DFlash2
checks sampled drafts exactly. SoloSpec's INT8 logits have not been through a
quality comparison for sampled output.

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
