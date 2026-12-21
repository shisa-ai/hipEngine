---
status: current
owns: Reasoning-control request contract, model-native level mapping, capability reporting, and engine-level budget layering.
---
# Reasoning controls

hipEngine keeps two layers separate:

- **Model-native setup** owns what the model was trained to understand: template
  variables, native effort names, default mode, off mode, system-prompt
  precedence, reasoning replay, and output channels. With no request controls,
  the model's template default applies.
- **Engine-level controls** are optional decode-time enforcement layered on top:
  tokenized thinking budgets (hard cap, soft-close logit bias, forced close
  sequence, EOS suppression, answer reserve), `logit_bias`,
  `suppress_token_ids`, `min_tokens`, stops, and grammar constraints. They do
  not create a native mode. On a model with no native off mode, a forced close
  is truncation, not off, and an explicit off request returns HTTP 400.

The native mapping is the primary contract. Engine-level effort defaults apply
only when the served generator declares `supports_thinking_budget=true` and the
request has not set explicit budget fields.

## Request fields and precedence

Chat requests accept these reasoning controls:

- Top level: `reasoning_effort`, `enable_thinking`, and the explicit budget
  fields `max_think_tokens`, `min_answer_tokens`, `hard_think_cap`,
  `soft_close_window`, `hard_close_message`, `hard_close_sequence`, and
  `thinking_token_budget`.
- Nested `thinking` or `reasoning` objects: `type` (`enabled`/`disabled`),
  `enabled`, `effort`, `allow_unbounded`, and the budget fields above plus
  `budget_tokens` and `max_tokens` (hard-cap aliases).
- `chat_template_kwargs`: `enable_thinking`, `reasoning_effort`,
  `thinking_budget` (hard-cap alias), and `reasoning_strength` on Muse Glimmer
  models.

Unset, enabled, and disabled stay distinct until the model adapter selects the
template default. Omission is preserved: a renderer does not receive `None` for
an unset variable when its template distinguishes `undefined` from a supplied
value.

Equivalent controls are accepted. Controls that disagree about on/off, or name
different resolved levels, return HTTP 400 naming both submitted fields. This
includes conflicts between top-level and nested fields and between two nested
objects. Off aliases are `none`, `off`, `disabled`, `disable`, `0`, `false`,
`nothink`, and `no_think`.

### Standard levels and resolution

The standard level order is:

`minimal` < `low` < `medium` < `high` < `xhigh` < `max`

Resolution rules:

1. A native level name passes through unchanged.
2. A standard name not present in the model's native scale rounds to the
   nearest native level, choosing upward on a tie.
3. A binary model collapses any level to on; an explicit off maps to the
   model's off mechanism when one exists.
4. Numeric strength strings (for example Muse Glimmer's `"8"`, `"32"`,
   `"256"`, `"512"`) resolve to their named native level. Numeric JSON values
   in effort fields are rejected with HTTP 400 naming the field.
5. Unknown effort names return HTTP 400 naming the submitted field and the
   model's supported values.
6. When a standard name was rounded or collapsed, the response reports the
   resolved level.

For models with no declared native scale, the generic path accepts the standard
levels and off; it rejects other names.

### Budget capability and error attribution

`supports_thinking_budget` declares whether the served generator can enforce
host token thinking budgets. When it is false, any explicit budget field
(including `chat_template_kwargs.thinking_budget` and nested aliases) returns a
parameter-specific HTTP 400 before sampling parameters are built. Effort-derived
budget defaults are also suppressed on those models; `reasoning_effort` remains
a template/prompt control.

Errors carry the submitted field in `error.param`, including nested fields such
as `thinking.effort`, `reasoning.enabled`, and
`chat_template_kwargs.reasoning_strength`.

## Per-model matrix

| Model | Native levels | Off | Default | Thinking budget | Notes |
| --- | --- | --- | --- | :---: | --- |
| Muse Glimmer 1.5 | `low`, `medium`, `high`, `xhigh` (strengths 8/32/256/512) | No (400) | `xhigh` | No | `minimal`→`low`, `max`→`xhigh`; numeric strength strings resolve to names; system/developer `reasoning strength:` line suppresses the request line |
| Muse Glimmer 1.0 | `low`, `medium`, `high`, `xhigh` (model-card set; template reads `reasoning_strength` directly) | No (400) | `high` | No | Names outside the set rejected; system/developer `reasoning strength:` line suppresses the request line; live 1.0 probe still open |
| Qwen4-35B-A3B | `low`, `high`, `xhigh` | Yes (`enable_thinking=false`) | `high` | Yes | `minimal`/`low`→`low`; `medium`→`high`; `max`→`xhigh` |
| Qwen3.8-Flash-Next | `low`, `medium`, `xhigh` | Yes (`enable_thinking=false`) | `xhigh` | Yes | `high`→`xhigh`; `minimal`→`low`; `max`→`xhigh` |
| Qwen3.8-27B | `low`, `medium`, `xhigh` | Yes (`enable_thinking=false`) | `xhigh` | Yes | Model-owned embedded-template renderer; mapping as Flash-Next |
| Qwen3.5 / Qwen3.6 | Binary `enable_thinking` | Yes | Artifact template (Qwen3.5 example: off) | Yes | Any level enables thinking |
| NemoChonk | `low`, `high`, `max` | No (400) | `high` | No | `minimal`/`low`→`low`; `medium`/`high`→`high`; `xhigh`/`max`→`max` |
| Gemma 4 | Binary `enable_thinking` | Yes | Off | No | Any level enables thinking; direct renderer follows template default |
| Laguna S 2.1 | Binary `enable_thinking` | Yes | On | No | Any level enables thinking |
| Hy4 Flash | `high` (`no_think` off) | Yes (`no_think`) | `high` | Yes | Any level→`high`; unknown values rejected |
| Inkling 2 Mini | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (numeric map) | Yes (`none`) | `high` | No | Model-owned embedded-template renderer |
| Generic Qwen-style path / Maple / dense Llama | Standard levels as prompt hints | Yes | Artifact/generic prompt | Depends on generator | Unknown names rejected; budget fields rejected where the generator declares no budget support |

A model-specific card carries the artifact evidence, mapping, and any live probe
result.

## Response and capability reporting

When a request supplied a reasoning control, non-streaming responses include
`hipengine.reasoning_controls`; streaming responses place the same block in the
final choice's `hipengine.reasoning_controls` on the done event when
`stream_options.include_hipengine=true`. The block carries the requested and
resolved values:

```json
{
  "enabled": true,
  "requested_effort": "medium",
  "resolved_level": "high",
  "rounded": true
}
```

`rounded` is present only when a standard name was rounded or collapsed. Numeric
strength aliases are exact native values and do not set `rounded`.

Responses with reasoning report the count in both
`usage.completion_tokens_details.reasoning_tokens` and
`usage.reasoning_tokens`, on non-streaming responses and on usage-bearing
streams, not only for tool calls.

`GET /v1/hipengine/capabilities` publishes the loaded model's declaration under
`features.reasoning_controls.model`:

- `native_levels`, `standard_levels`, and `standard_resolution`
- `supports_off`, `off_value`, and `default`
- `binary`, `numeric_strengths`, and `system_override`
- `supports_thinking_budget` and `chat_template_family`

The surrounding `features.reasoning_controls` block keeps the server-wide field
list, token-budget policy, and tokenizer-backed enforcement flags.

## Engine-level controls

Mechanically, `ThinkingBudgetState` tracks reasoning/answer tokens and
close-sequence progress:

- `soft_close_window` adds a positive sparse logit-bias ramp to the first close
  token during the final N reasoning tokens before the hard cap.
- `hard_think_cap` queues the close sequence (`</think>` or a validated
  `hard_close_sequence`) and forces it through normal token selection.
- EOS is suppressed while the row is in reasoning/closing phase when an EOS
  token id is available.
- `min_answer_tokens` reserves room for the final answer or tool call; it does
  not require that many answer tokens before EOS.
- `max_think_tokens` supplies the hard cap when no separate hard cap is set.
- General `logit_bias`, `suppress_token_ids`, `min_tokens`, and stop controls
  remain separate sampling parameters.

Token-string bias keys are not lowered. A thinking budget is currently a
native-sampler blocker and runs on the host or processed-argmax path. Without
tokenization, budget controls degrade to prompt hints; the capabilities block
reports whether tokenizer-backed enforcement is available.

## Tests and evidence

- `tests/test_integration_server_reasoning_controls.py`: per-model HTTP
  normalization, defaults, off handling, budget rejection, capability payload,
  resolved-level metadata, and reasoning usage.
- `tests/test_integration_server_muse_chat.py` and
  `tests/test_unit_muse_glimmer_chat.py`: Muse 1.5 template rendering, levels,
  off rejection, conflicts, and metadata.
- `tests/test_unit_qwen4_exp_qwen4_chat_template.py`,
  `tests/test_unit_gemma4_chat.py`: direct renderer defaults and template
  parity.
- `docs/campaigns/REASONING-CONTROLS.md`: campaign history, live Muse probes,
  and open live-probe items.
