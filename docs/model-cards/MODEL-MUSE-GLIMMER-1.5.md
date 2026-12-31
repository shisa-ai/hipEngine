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
verification. Ordinary generation keeps its usual target arithmetic. If no
target projection qualifies, DFlash uses exact verification and reports the
reason in `telemetry.diagnostics['verify_fallback']`.

**Drafted requests that sample or use penalties** choose their verifier on their
own. `fast` checks them with INT8 as well: every token is drawn from the target's
INT8 logits with the request's own seed, so a seed can give other text than
without drafts. `production` and `strict` draw from the exact logits. These
requests check chains, not trees.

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
