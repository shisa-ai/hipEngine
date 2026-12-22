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

Equivalent controls are accepted. These return HTTP 400 naming both submitted
fields, including conflicts between top-level and nested fields and between two
nested objects:

- controls that disagree about on/off;
- efforts that resolve to different native levels;
- efforts that resolve to the same native level but select different engine
  budgets (a binary model collapses `low` and `high` to on, but their host
  budgets are 512 and 16384 tokens; `xhigh` and `max` share a budget and are
  equivalent);
- two values for one budget: the hard-cap synonyms `hard_think_cap`,
  `thinking_token_budget`, `chat_template_kwargs.thinking_budget`, and nested
  `budget_tokens`, `max_tokens`, `hard_think_cap`; and each of
  `max_think_tokens`, `min_answer_tokens`, `soft_close_window`,
  `hard_close_message`, `hard_close_sequence` with its nested copy. Different
  budget kinds are not synonyms: an explicit hard cap still wins over
  `max_think_tokens`;
- `thinking.allow_unbounded` and `reasoning.allow_unbounded` with different
  values;
- an explicit off together with any budget field or `allow_unbounded=true`.

`allow_unbounded=true` removes the effort-derived host cap; an explicit hard cap
or `max_think_tokens` still applies. It only lifts a cap: it never opens
reasoning on a template that defaults to off, and on a model without thinking
budgets it is already satisfied (a no-op).

Off aliases are `none`, `off`, `disabled`, `disable`, `0`, `false`, `nothink`,
and `no_think`.

### Effective reasoning state

The server resolves each request once against the served model's declaration
and hands the same state to the renderer, grammar, tool-call constraint,
sampler budget, and response metadata. It carries two things:

- **The requested state**, with omission preserved. The renderer receives only
  the variables the request set, so a template that tests `is undefined`
  renders its own default.
- **The effective state**: what the rendered prompt does with reasoning. With
  no control it is the template default from the declaration (effort-scale
  templates open reasoning at their default level; binary templates use their
  default). Grammar `reasoning_open`, the tool constraint's reasoning markers,
  and whether a sampler budget is installed all follow it.

Omission and the explicit default are the same request. On an effort-scale
template, omission renders the default level and, where the generator supports
thinking budgets, installs that level's host budget. An on/off template has no
level: reasoning that is on without one (omission on a default-on template,
`enable_thinking: true`, or the effort aliases `on`, `enable`, `enabled`,
`true`) gets the `high` host budget, and those aliases are equivalent to
`high` in conflict checks. A named level such as `low` keeps its own budget.

When the effective state is on, answer-phase constraints start after the
reasoning block closes. JSON-object forcing defers to reasoning through a
thinking-budget phase tracker: with no budget requested, the server installs
one (the close sequence, capped at the generation budget). On a generator
without thinking-budget support, JSON-object forcing is skipped while
reasoning is open, and the answer is still validated against the schema.

When the effective state is off and the model declares
`reasoning_off_suppress_markers` (Inkling 2: `<|content_thinking|>`), the
server suppresses each marker's token, for a model whose off level is only a
hint. A marker that is not a single token is a server error.

A budget field on a model whose template defaults to off (with no explicit
on/off) opens reasoning natively: the renderer receives `enable_thinking=true`,
so the prompt and the sampler budget agree. With no declaration (the generic
renderer), the effective state is unknown and each consumer keeps the generic
rule: grammar treats reasoning as closed unless a control enabled it, and the
tool constraint allows a reasoning block unless it was disabled.

### Where a model's declaration comes from

For template-driven models the declaration comes from what the template
renders, not from its text. The server renders a one-turn conversation with no
control, with `enable_thinking` true and false, with each standard level, with
each off alias, and with a nonsense level:

- A template that rejects the nonsense level validates its levels: accepted
  names are native levels, names that render the same prompt are aliases
  (reported as rounded), the level whose render matches the no-control render
  is the default, and an accepted off alias or a distinct
  `enable_thinking=false` render means off exists.
- A template that ignores every level but changes with `enable_thinking` is
  binary, with the default read from which render matches.
- A template that accepts any string (Muse Glimmer 1.0) cannot tell a trained
  level from a typo; the adapter's declared set applies, with its provenance on
  the model card.

Text-only facts (Muse numeric strengths, system-prompt override) come from the
template text.

### Structured-output instructions

`response_format`, `guided_json`, `guided_regex`, `guided_choice`, and
`guided_patch` instructions are always added to the prompt, on every renderer.
Model-owned renderers receive them appended to the first system or developer
message (or as a new leading system message). Grammar support adds constrained
decoding on top; it does not decide whether the model sees the instructions.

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
| Muse Glimmer 1.0 | `low`, `medium`, `high`, `xhigh` (template reads `reasoning_strength` directly; set confirmed by live probe) | No (400) | `high` | No | Names outside the set rejected; `minimal`/`none`/`0` behave like `low` on weights; system/developer `reasoning strength:` line suppresses the request line |
| Qwen4-35B-A3B | `low`, `high`, `xhigh` | Yes (`enable_thinking=false` or effort `off`) | `high` | Yes | `minimal`/`low`→`low`; `medium`→`high`; `max`→`xhigh` |
| Qwen3.8-Flash-Next | `low`, `medium`, `xhigh` | Yes (`enable_thinking=false`) | `xhigh` | Yes | `high`→`xhigh`; `minimal`→`low`; `max`→`xhigh` |
| Qwen3.8-27B | `low`, `medium`, `xhigh` | Yes (`enable_thinking=false`) | `xhigh` | Yes | Model-owned embedded-template renderer; mapping as Flash-Next |
| Qwen3.5 / Qwen3.6 | Binary `enable_thinking` | Yes | Artifact template (Qwen3.5 example: off) | Yes | Any level enables thinking |
| NemoChonk | `low`, `high`, `max` | No (400) | `high` | No | `minimal`/`low`→`low`; `medium`/`high`→`high`; `xhigh`/`max`→`max` |
| Gemma 4 | Binary `enable_thinking` | Yes | Off | No | Any level enables thinking; direct renderer follows template default |
| Laguna S 2.1 | Binary `enable_thinking` | Yes | On | No | Any level enables thinking |
| Hy4 Flash | `high`, `max` | Yes (`no_think`) | `high` | Yes | `minimal`/`low`/`medium`→`high`; `xhigh`→`max`; unknown values rejected |
| Inkling 2 Mini | `minimal`, `low`, `medium`, `high`, `max` (numeric map 0.1/0.2/0.7/0.9/0.99) | Yes (`none`, 0.0, plus `<\|content_thinking\|>` suppressed) | `high` | No | Model-owned embedded-template renderer and message-channel parser; the template maps `xhigh` and `max` to the same 0.99, so `xhigh` is reported as rounded to `max` |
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
`usage.completion_tokens_details.reasoning_tokens` (the OpenAI field) and
`usage.reasoning_tokens` (a hipEngine extension that predates this contract,
kept for existing HTTP clients; `hipengine chat` reads either field), on
non-streaming responses and on usage-bearing streams, not only for tool calls.

`GET /v1/hipengine/capabilities` publishes the loaded model's declaration under
`features.reasoning_controls.model`:

- `native_levels`, `standard_levels`, and `standard_resolution`
- `supports_off`, `off_value`, and `default`
- `binary`, `numeric_strengths`, and `system_override`
- `supports_thinking_budget` and `chat_template_family`
- `off_mechanism`: `template` (the native off value alone gives no
  reasoning), `template_and_token_suppression` (the native value is only a
  hint, so the engine also suppresses `off_suppressed_markers`; Inkling 2), or
  `null` when off is unsupported. `native_off_guaranteed` is `false` for the
  suppression case, so a client comparing reasoning modes knows off is partly
  engine-enforced.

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
  resolved-level metadata, reasoning usage, and the effective state reaching
  grammar, tool constraints and sampler budgets, plus structured-output
  instructions on model-owned renderers.
- `tests/test_unit_reasoning_template_probe.py`: declarations derived from
  template renders (aliases, defaults, off, permissive templates).
- `tests/test_integration_server_request_semantics.py`: budget lowering and
  conflicting budget synonyms.
- `tests/test_integration_server_muse_chat.py` and
  `tests/test_unit_muse_glimmer_chat.py`: Muse 1.5 template rendering, levels,
  off rejection, conflicts, and metadata.
- `tests/test_unit_qwen4_exp_qwen4_chat_template.py`,
  `tests/test_unit_gemma4_chat.py`: direct renderer defaults and template
  parity.
- `docs/campaigns/REASONING-CONTROLS.md`: campaign history, live Muse probes,
  and open live-probe items.
