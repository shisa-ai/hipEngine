---
status: current
owns: Qwen3.8-27B dense GGUF chat and reasoning-control mapping.
---
# Qwen3.8-27B

Qwen3.8-27B is a dense Qwen3.x GGUF model. The Qwen3.5/3.8 GGUF generator
renders the artifact's embedded chat template directly through its model-owned
`render_chat_prompt` path.

## Reasoning controls

The template accepts `low`, `medium`, and `xhigh`, remaps `high` to `xhigh`,
and defaults to `xhigh`; `enable_thinking=false` pre-closes the thought block.
Standard names resolve by nearest native level: `minimal`/`low`→`low`,
`medium`→`medium`, and `high`/`xhigh`/`max`→`xhigh`. Off aliases send
`enable_thinking=false` without an effort. Effort-derived thinking budgets
apply because the generator declares thinking-budget support. See
[Reasoning controls](../reference/REASONING-CONTROLS.md) for the contract,
response metadata, and capability payload.

The campaign record and open live-parity items are in
[REASONING-CONTROLS.md](../campaigns/REASONING-CONTROLS.md#qwen38-27b).
