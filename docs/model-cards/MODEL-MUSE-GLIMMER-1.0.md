---
status: current
owns: Muse Glimmer 1.0 30B GGUF support: ATEM chat and reasoning-control mapping.
---
# Muse Glimmer 1.0

Muse Glimmer 1.0 30B runs through `hipengine.LLM` and `hipengine serve` from
its GGUF artifact, rendering the embedded template directly.

## Reasoning controls

The 1.0 template reads `reasoning_strength` directly, accepts any string, and
defaults to `high`; it has no effort map or value validation. hipEngine
accepts `low`, `medium`, `high` and `xhigh`, rejects other names, and returns
HTTP 400 for off aliases. The set comes from a live probe on
`Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` (gfx1151, greedy, 2026-12-22):
reasoning length rises `low` < `medium` < `high` < `xhigh` (median 228, 285,
508, 526 characters; 7/7 correct at each, including tool calls and JSON
schema). Undeclared strings fall onto declared levels: `minimal`, `none` and
`0` behave like `low`, `max` like `high`. No string disables reasoning. See
[REASONING-CONTROLS.md](../campaigns/REASONING-CONTROLS.md#muse-glimmer-10-probes).
Thinking budgets are unsupported and explicit budget fields return HTTP 400.
See [Reasoning controls](../reference/REASONING-CONTROLS.md).
