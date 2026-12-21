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
currently maps the model-card names `low`, `medium`, `high`, and `xhigh`,
rejects names outside that set, and returns HTTP 400 for off aliases. Live
probes for the trained level set, off behavior, and output channels remain
open; the campaign record is
[REASONING-CONTROLS.md](../campaigns/REASONING-CONTROLS.md#muse-glimmer-10-30b).
Thinking budgets are unsupported and explicit budget fields return HTTP 400.
See [Reasoning controls](../reference/REASONING-CONTROLS.md).
