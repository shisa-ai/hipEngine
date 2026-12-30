---
status: current
owns: Muse Glimmer 1.5 30B GGUF support: ATEM chat, reasoning controls, vision, prefix reuse, and measured coverage.
---
# Muse Glimmer 1.5

Muse Glimmer 1.5 30B runs through `hipengine.LLM` and `hipengine serve` from
its GGUF artifact with the embedded chat template rendered directly. See the
[server setup](../API.md#muse-glimmer-15) for launch and vision commands. With
the projector loaded, [any message can hold images](../API.md#images-in-a-conversation).

## Greedy DFlash on gfx1100

The default `production` profile selects the validated INT8 verifier for greedy
DFlash on gfx1100 when `speculative_provider="dflash"` and a matching
`draft_model` are attached and the caller uses
`LLM.generate_speculative_detailed`. Look for
`muse_glimmer_dflash_uniform_int8` in
`telemetry.decode_state.execution_path`. `execution_profile="fast"` selects the
same route; `execution_profile="strict"` keeps the exact ordinary-decode
arithmetic.

The verifier quantizes activations to INT8 for projections whose Q4_K scales
and minimums are uniform within each block. It reads the same weights as
prefill and decode. **Greedy output can differ from strict and ordinary decode.**
Only the prompt remains reusable after generation. Ordinary generation and
requests that require target sampling or logit processing keep their usual
arithmetic. See the
[W7900 comparison](../campaigns/GFX1100-GLIMMER-CITRI.md) and the promotion
gate record below it.

The 16-row INT8 tree starts on a HIP graph. After 256 launches of that graph,
hipEngine tries to replay it as a retained GPU command buffer (`pm4`). This
keeps the setup cost off short sessions. A successful switch keeps one queue
across attention mode changes. Chains still use HIP. Check per-request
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
