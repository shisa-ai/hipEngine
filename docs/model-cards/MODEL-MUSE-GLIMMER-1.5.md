---
status: current
owns: Muse Glimmer 1.5 30B GGUF support: ATEM chat, reasoning controls, vision, prefix reuse, and measured coverage.
---
# Muse Glimmer 1.5

Muse Glimmer 1.5 30B runs through `hipengine.LLM` and `hipengine serve` from
its GGUF artifact with the embedded chat template rendered directly. See the
[server setup](../API.md#muse-glimmer-15) for launch and vision commands. With
the projector loaded, [any message can hold images](../API.md#images-in-a-conversation).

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
