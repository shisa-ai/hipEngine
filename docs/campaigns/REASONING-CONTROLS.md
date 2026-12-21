---
status: current
owns: Audit and proposed plan for standard reasoning on/off/level controls across served chat models, the per-model mapping matrix, and the documentation scope.
---
# Reasoning controls across served models

Last updated: 2026-12-22

Status: **Muse rendering shipped; shared normalization proposed.** `ab299ead0`
supersedes the strength-zero workaround in `152dca026`. Muse uses the embedded
GGUF template when present and rejects explicit off with HTTP 400. On 1.5,
`low` still reasons. The local 1.0 template reads `reasoning_strength` directly
and defaults to `high`; its live level/off behavior still needs a probe. The
cross-model mappings below need lead review.

This is a campaign/proposal record, not a binding contract. The durable
contract after approval should live in a reference document and in the model
cards, as described under [Documentation](#documentation).

## Problem

The OpenAI-compatible surface accepts several spellings of the same control:

- `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`
- `enable_thinking`: boolean
- `thinking` / `reasoning`: object or string forms, including `type`,
  `enabled`, and `effort`
- `chat_template_kwargs.enable_thinking`, `chat_template_kwargs.reasoning_effort` and
  `chat_template_kwargs.reasoning_strength`

The server collapses these into a `_ThinkingControl`. Model-owned renderers
then receive `enable_thinking` and, depending on the renderer, either
`reasoning_effort` or `reasoning_strength`. That translation is currently
inconsistent across models: some models receive a value their template does not
understand, some silently ignore a level, some map `none` to a still-thinking
mode, and most model-owned renderers receive `enable_thinking=False` when the client
sent no reasoning control at all.

## Current findings

### 1. Default when no control is sent

`_model_template_thinking_enabled()` returns `False` when `_ThinkingControl`
has neither an explicit `enabled` value nor any effort/budget field. The server
passes that result to model-owned renderers except those declaring
`chat_template_reasoning_strength` (Muse), which receive `thinking.enabled`
directly. An omitted control stays `None` on that path.

Effects by model:

- **Gemma 4**: renders the empty thought channel; thinking is off by default.
- **Qwen4-35B / Flash-Next**: renders `Reasoning effort is set to off.`; thinking
  is off by default.
- **Laguna S 2.1**: renders the pre-closed `</think>` marker; thinking is off by
  default.
- **Hy4 Flash**: renders `no_think`; thinking is off by default.
- **NemoChonk**: selects `reasoning_effort: "low"` instead of the model default
  `high`.
- **Muse Glimmer**: leaves the effort unset. The 1.5 template defaults to
  `xhigh` unless system instructions already specify `Reasoning strength:`.
  Such instructions also override a request-level effort.

Gemma 4 needs a default policy decision: its embedded template defaults to off,
but its direct hipEngine renderer defaults to on.

### 2. Disable values collide with template validation

`_thinking_control_from_request()` sets `enabled=False` for `none`, `off`,
`disabled`, `disable`, `0`, `false`, `nothink`, and `no_think`, but leaves the
original `effort` string in place.

For a renderer with `chat_template_reasoning_effort = True` (currently
Qwen4Exp), the server passes both `enable_thinking=False` and
`reasoning_effort="none"`. The Qwen4-35B template rejects that combination
as a conflict. Flash-Next instead skips effort validation when disabled.
Omit the effort for both templates when disabling.

The server can also overwrite an explicit disable during normalization. With
Muse 1.5, `enable_thinking=false` plus `thinking.enabled=true` renders strength
`512`. For `thinking.type=disabled` alone the server returns 400 but names
`enable_thinking`, not the submitted field.

### 3. Standard levels are passed through without per-model normalization

- **Qwen4-35B-A3B** template accepts `xhigh`, `high`, `low`, `off` (default
  `high`). It rejects `medium`, `minimal`, and `max`.
- **Qwen3.8-Flash-Next / Qwen4Exp** template accepts `xhigh`, `medium`, `low`
  (default `xhigh`), remaps `high` to `xhigh`, and rejects `minimal`, `max`,
  `off` as an effort value, and the other disable aliases.
- **NemoChonk** model settings declare `low`, `high`, `max` (default `high`).
  `accepts_none: true` means an omitted request setting resolves to the default;
  it is not an off mode. The model has no documented off mode.
- **Hy4 Flash** accepts only `high` and `no_think`.
- **Gemma 4**, **Laguna S 2.1**, **Qwen3.5**, and **Qwen3.6** templates expose
  `enable_thinking` only; they have no native effort scale.
- **Inkling 2 Mini** has an embedded template with a full effort map
  (`none=0.0`, `minimal=0.1`, `low=0.2`, `medium=0.7`, `high=0.9`,
  `xhigh=0.99`, `max=0.99`, default `0.9`), but the generator has no
  `render_chat_prompt`, so the server currently uses the generic Qwen-style
  renderer and never reaches that template.
- **Qwen3.8-27B** has a template that accepts `low`, `medium`, `xhigh`
  (remapping `high` to `xhigh`, default `xhigh`), but the Qwen35 generators have
  no model-owned renderer, so the server uses the generic renderer and its
  prompt hints instead.
- **Generic Qwen-style path** (Qwen3.5, Qwen3.6, Qwen3.8, Ornith, Maple,
  LlamaDense): disables with a pre-closed `<think>` block; any other effort is
  a soft prompt hint plus, where the generator supports it, host token-budget
  defaults. Unknown effort strings are accepted and treated as "concise".

### 4. Thinking-budget capability declaration is incomplete

`supports_thinking_budget` defaults to `True` unless a generator sets it false.
Laguna, LlamaDense, NemoChonk, and Muse declare `False`. Inkling 2 rejects
thinking-budget fields in `_validate_request` but does not declare
`supports_thinking_budget = False`; an effort request can therefore attach a
budget that Inkling later rejects.

Hy4, Qwen4Exp, Qwen3.5, Qwen3.6, Qwen3.8, and Maple use the sampler budget
path. Verify Gemma 4 separately: the generator references a sampler budget,
but its model card lists thinking budgets as unsupported.

The flag suppresses effort-derived defaults, not explicit fields. In a mock
Muse HTTP request, `thinking_token_budget` reached sampling as a hard cap,
while `soft_close_window` alone produced no cap or close tokens. A direct
generator rejection test does not establish the HTTP response for either.

## Capability evidence

| Model | Artifact / source evidence | Native reasoning control |
| --- | --- | --- |
| Muse Glimmer 1.5 | Embedded GGUF template (`reasoning_effort_map`); `hipengine/chat/muse_glimmer.py` | Numeric strength `low=8`, `medium=32`, `high=256`, `xhigh=512`; default `xhigh`; no off mode |
| Muse Glimmer 1.0 30B | Local `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` template; `muse_reasoning_effort` and `render_muse_glimmer_template` | Template reads `reasoning_strength` directly and defaults to `high`; no effort map or value validation. hipEngine currently rejects off; native level names and off behavior need a live 1.0 probe. |
| Qwen4-35B-A3B | Local Qwen4 GGUF template; `tests/fixtures/qwen4exp_chat_template.jinja` is the Flash-Next template | `xhigh`, `high`, `low`, `off`; default `high` |
| Qwen3.8-Flash-Next | `tests/fixtures/qwen4exp_chat_template.jinja`; local Qwen3.8-Flash-Next GGUF | `xhigh`, `medium`, `low`; `high` remaps to `xhigh`; default `xhigh` |
| Qwen3.8-27B | Local Qwen3.8-27B GGUF template | `low`, `medium`, `xhigh`; `high` remaps to `xhigh`; default `xhigh`; `enable_thinking=false` pre-closes |
| Qwen3.5 / Qwen3.6 | Local GGUF templates | `enable_thinking` only |
| NemoChonk | `/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json` `model_settings_builder`; checkpoint README; Mistral reasoning docs | `low`, `high`, `max`; default `high`; no off mode |
| Gemma 4 | Local Gemma 4 GGUF template; `hipengine/chat/gemma4.py` | `enable_thinking` only; template default false, hipEngine renderer default true |
| Laguna S 2.1 | Local Laguna GGUF template; `hipengine/chat/poolside_v1.py` | `enable_thinking` only; template default true |
| Hy4 Flash | Hy4 upstream `finetune` README and model card; `hipengine/generation/hy4_gguf.py` | `reasoning_effort` `high` or `no_think`; default `high` |
| Inkling 2 Mini | Local `Inkling-2-Mini-UD-Q4_K_M.gguf` template | Numeric effort map covering `none` through `max`; default `high` (`0.9`) |
| Generic Qwen-style path | `hipengine/server/api.py` `render_chat_prompt` | Pre-closed `<think>` for off; prompt hint plus host budget for levels |
| LlamaDense | Checkpoint ChatML template; `hipengine/tokenization/llama_dense.py` | Template may use `enable_thinking`; no effort scale |

**Why Muse 1.5 rejects off.** In the [1.5 reasoning-off probe](../../benchmarks/EXPERIMENTS.md)
(2026-12-22, UD-Q4_K_XL, gfx1151, five greedy prompts), strength zero still
produced 9–64 reasoning tokens. Removing the strength line and `self` produced
52–310. Blocking `=self` eliminated reasoning on those prompts but lost the
weather tool call. None of these is a supported off mode. The probe did not
test 1.0; the 1.0 template has no map or validation, so its off behavior must
be measured before the current 400 is treated as a 1.0 capability claim.

External evidence used for the two non-template cases:

- Mistral reasoning documentation: `reasoning_effort` values are model-specific;
  Mistral Large 4 does not accept `none`, `minimal`, `xhigh`, or `max`, and
  always reasons. NemoChonk's checkpoint README lists only `low`, `high`, and
  `max`.
- Tencent Hy4 documentation: Hy4 accepts only `no_think` and `high`; other
  values raise an error.
- oMLX issue #6607 records the same NemoChonk aliasing problem: generic levels
  reached `[MODEL_SETTINGS]` unchanged. Its proposed fix aliases off/minimal to
  `low`, medium to `high`, and xhigh to `max`, but that is a UI convenience
  choice; it still leaves reasoning on for `off`.

## Proposed mapping

The proposed rule is: normalize standard request values to the model's native
control; never silently downgrade a request for a capability the model lacks.
When the model cannot represent the requested mode, return HTTP 400 naming the
supported values and the missing capability.

Disable aliases are `none`, `off`, `disabled`, `disable`, `0`, `false`,
`nothink`, and `no_think`. Standard non-disable levels are `minimal`, `low`,
`medium`, `high`, `xhigh`, and `max`.

| Model | Disable (`none` / off / `enable_thinking=false`) | `minimal` | `low` | `medium` | `high` | `xhigh` | `max` | Default (no control) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Muse Glimmer 1.5 | **400: no off mode** | `8` | `8` | `32` | `256` | `512` | `512` | `512` (`xhigh`) |
| Muse Glimmer 1.0 30B | **TBD: probe 1.0 off** (current code returns 400) | verify | verify | verify | verify | verify | verify | `high` (confirmed template default) |
| Qwen4-35B-A3B | `off` | `low` | `low` | `high` | `high` | `xhigh` | `xhigh` | `high` |
| Qwen3.8-Flash-Next | `enable_thinking=false` | `low` | `low` | `medium` | `xhigh` | `xhigh` | `xhigh` | `xhigh` |
| NemoChonk | **400: no off mode** | `low` | `low` | `high` | `high` | `max` | `max` | `high` |
| Gemma 4 | `enable_thinking=false` | on | on | on | on | on | on | on |
| Laguna S 2.1 | `enable_thinking=false` | on | on | on | on | on | on | on |
| Hy4 Flash | `no_think` | `high` | `high` | `high` | `high` | `high` | `high` | `high` |
| Inkling 2 Mini | `none` (`0.0`) | `minimal` (`0.1`) | `low` (`0.2`) | `medium` (`0.7`) | `high` (`0.9`) | `xhigh` (`0.99`) | `max` (`0.99`) | `high` (`0.9`) |
| Qwen3.5 / Qwen3.6 generic | pre-closed `<think>` | hint | hint | hint | hint | hint | hint | thinking on |
| Qwen3.8-27B generic (current) | pre-closed `<think>` | hint | hint | hint | hint | hint | hint | thinking on |
| Ornith / Maple / LlamaDense generic | pre-closed `<think>` | hint | hint | hint | hint | hint | hint | thinking on |

Notes:

- **Gemma 4, Laguna, Hy4**: these models have only two modes. A level request
  enables thinking; it cannot select a finer level. The mapping is documented as
  on/off, not as a silent level downgrade.
- **NemoChonk**: `low` is the minimum native mode and still reasons. Mapping
  `none`/`off` to `low` would repeat the Muse bug: the user asks for off and
  still gets reasoning. The proposal is a named 400 instead.
- **Qwen4-35B medium**: the native template has no `medium`; `high` is the
  nearest upper level, matching the oMLX Qwen4/NemoChonk alias convention. The
  alternative is to reject `medium`; this needs a decision.
- **Qwen4Exp / Qwen3.8-27B**: `high` is natively remapped to `xhigh` by the
  templates. Normalizing explicitly makes the mapping visible and lets the host
  budget table use the resolved level.
- **Generic Qwen-style path**: `minimal` and `low` map to the existing "very
  brief" hint; `medium` to "concise"; `high`/`xhigh`/`max` to "focused but
  complete", with the existing token-budget defaults. Unknown values should be
  rejected before rendering instead of becoming "concise".
- **Qwen3.8-27B**: the template's native `low`/`medium`/`xhigh` instructions are
  not currently used because the Qwen35 generators use the generic renderer.
  Adding a model-owned renderer is a separate decision; the generic mapping
  remains valid until then.

## Server-level changes proposed

1. **Preserve omission.** Keep unset, enabled and disabled distinct until the
   model adapter selects its default. Do not pass `None` to a template that
   distinguishes an undefined variable from a supplied value.
2. **Normalize disable before rendering.** For Qwen4Exp, pass
   `enable_thinking=False` without an effort. For Hy4, use `no_think`; for
   Gemma/Laguna, use `enable_thinking=False`. Keep Muse's HTTP 400.
3. **Validate efforts by capability.** Accept standard names and documented
   adapter aliases. Keep Muse 1.5 numeric strength strings (`8`, `32`, `256`,
   `512`) distinct from token budgets. Reject unknown values with HTTP 400
   naming the submitted field and supported values.
4. **Make conflicts explicit.** Decide whether `enable_thinking=false` plus a
   non-off `reasoning_effort` is a 400 or whether disable wins. The proposal is
   a 400 naming both fields, because silently discarding the effort hides a
   client mistake. Check nested aliases before merging them into a single
   value. Accept equivalent controls; do not silently re-enable thinking.
5. **Normalize per model before budget defaults.** Resolve standard aliases to
   the model's native level first, then apply the host thinking-budget table
   from the resolved level. For example, if Qwen4-35B maps `medium` to `high`,
   use the `high` budget rather than the `medium` budget.
6. **Declare budget capability accurately.** Set
   `supports_thinking_budget = False` on Inkling 2 unless thinking budgets are
   implemented there. Keep the existing false declarations on Laguna,
   LlamaDense, NemoChonk, and Muse. Reject unsupported explicit budget fields
   at the HTTP boundary, including standalone hints, before building sampling
   parameters.
7. **Preserve error attribution.** `ab299ead0` added `ChatRequestError` in
   `hipengine/chat/errors.py` and the HTTP 400 handler. Reuse it. Carry the
   source field through normalization so `thinking.effort` and
   `chat_template_kwargs.reasoning_effort` keep their original paths.

## Open decisions for review

1. **NemoChonk disable behavior.** Proposed: HTTP 400 naming `low`, `high`,
   `max` and stating that NemoChonk has no off mode. Alternative: alias
   `none`/`off` to `low` for client compatibility (oMLX does this). The first
   follows the repository's "fail loudly instead of silent downgrade" rule.
2. **Qwen4-35B `medium`.** Proposed: map to `high`. Alternative: HTTP 400
   naming `low`, `high`, `xhigh`.
3. **Conflict precedence.** Proposed: HTTP 400 for
   `enable_thinking=false` plus a non-off effort. Alternative: disable wins
   and the effort is dropped. Apply the same policy to nested conflicts.
4. **Qwen3.8-27B rendering.** Proposed for this pass: keep the generic renderer
   and document its prompt-hint/budget mapping. Alternative: add a model-owned
   Qwen3.8 renderer that uses the embedded template's native
   `low`/`medium`/`xhigh` instructions.
5. **Inkling 2 renderer scope.** Proposed: add a model-owned renderer that uses
   the embedded effort-map template, and declare budgets unsupported. This is
   the only served chat model whose template already supports every standard
   level but is currently bypassed.
6. **LlamaDense / Maple / Ornith.** Proposed: keep the generic renderer and
   document on/off plus soft hints; do not add per-model renderers in this
   pass. LlamaDense direct `tokenize_chat` already uses its checkpoint template;
   the server path uses the generic ChatML renderer.
7. **Gemma 4 default.** The matrix proposes on to match the direct renderer.
   Keeping the template and HTTP default off avoids changing existing requests.
8. **Muse Glimmer 1.0 levels and off.** The local 1.0 template reads
   `reasoning_strength` directly (default `high`) and accepts arbitrary strings.
   Run a live 1.0 probe over `low`/`medium`/`high`/`xhigh`/`minimal`/`max`,
   `0`, and off before deciding whether to alias standard levels, validate the
   name set, or reject off. Current hipEngine passes non-disable names through
   and rejects off with 400.
9. **Capabilities endpoint.** Optional follow-up: publish a
   `reasoning_controls` block per loaded model in
   `GET /v1/hipengine/capabilities` (supported levels, off support, default,
   budget support) so clients do not have to guess from model names. This is
   not required for the mapping fix.

## Implementation plan after approval

1. **Server normalization layer.** Add the standard effort set, disable
   detection, conflict validation, and a model-protocol hook for native level
   mapping and default-on behavior. Keep `_ThinkingControl` as the internal
   request state; add resolved native effort to the render path rather than
   rewriting the public schema.
2. **Per-model adapters.**
   - Muse: the local 1.0 GGUF template is confirmed to read
     `reasoning_strength` directly with default `high`; run the live 1.0
     strength/off probe before assigning aliases. Compare both versions with
     upstream rendering, including system overrides and assistant history with
     tool calls.
   - Qwen4Exp: normalize effort against the embedded template's allowed values
     (`xhigh/high/low/off` vs `xhigh/medium/low`) and handle disable without a
     conflict.
   - NemoChonk: map `minimal`/`low`/`medium`/`high`/`xhigh`/`max` to
     `low`/`high`/`max`; reject off; default `high`.
   - Hy4: map disable to `no_think`, all levels to `high`; default `high`.
   - Gemma 4 and Laguna: map disable to `enable_thinking=False`, all levels to
     true; default on.
   - Inkling 2: add embedded-template renderer and budget declaration if
     approved.
3. **Generic path.** Validate unknown effort names; keep the existing prompt
   hints and token-budget defaults; ensure `supports_thinking_budget=False`
   models do not receive budget fields.
4. **Tests.** Add a table-driven unit test per model covering: default no
   control, each standard level, disable aliases, `enable_thinking=false`,
   conflicting controls, unknown value, and the rendered marker or model
   setting. Add HTTP integration tests with fake model-owned renderers for
   default-on, 400s, and budgets. Where local GGUF templates exist, assert the
   rendered output against the real template fixture.
   - For Muse 1.5, test `self → commentary → tool` with and without streaming.
   - Preserve structured image parts through the HTTP route. With the real 1.5
     template, flattening the image into text escapes `<|patch|>` as `< |patch|>`.
     The backend then prepends the missing marker before the prompt. Check image
     positions, message history and literal text escaping, not just marker count.
5. **Validation.** Run the targeted unit/integration tests, `python3
   scripts/docs/check_all.py`, and the narrowest relevant test tier. No GPU is
   needed for the mapping tests; live generation smoke tests are optional and
   only for models whose artifacts are present.

## Documentation

The campaign doc is history and does not bind future work. After the mapping is
approved and implemented, add durable documentation:

- **`docs/reference/REASONING-CONTROLS.md`** (status `current`): canonical
  request-field precedence, standard level set, per-model capability matrix,
  default behavior, and 400 rules. Link it from `docs/API.md` and
  `docs/MODELS.md`.
- **Model cards:** add a short "Reasoning controls" section to existing cards:
  - `docs/model-cards/MODEL-GEMMA4.md`
  - `docs/model-cards/MODEL-NEMOCHONK.md`
  - `docs/model-cards/MODEL-QWEN4-35B-A3B.md`
  - `docs/model-cards/MODEL-INKLING2-MINI.md`
- **New model cards for models currently lacking one:** at minimum Muse Glimmer
  (30B and 1.5) and Qwen3.8-27B, since both are served chat models with
  different reasoning scales. If the lead wants complete coverage, also add
  compact cards for Laguna S 2.1, Hy4 Flash, Qwen3.5/3.6, Ornith, Maple, and
  dense Llama.
- **`docs/MODELS.md`:** add a "Reasoning controls" summary column or a short
  section pointing to the reference matrix, and link the new model cards.
- **`docs/API.md`:** replace the current Qwen-centric reasoning paragraphs with
  a pointer to the reference contract and the model-specific exceptions
  (NemoChonk no-off, Hy4 two-mode, Muse numeric scale).

## Evidence index

Local code and fixtures:

- `hipengine/server/api.py`: `_thinking_control_from_request`,
  `_model_template_thinking_enabled`,
  `_render_chat_prompt_with_model_protocol`, `_THINKING_EFFORT_DEFAULTS`
- `hipengine/chat/muse_glimmer.py`, `hipengine/chat/errors.py`,
  `hipengine/chat/qwen4_exp.py`, `hipengine/chat/gemma4.py`,
  `hipengine/chat/poolside_v1.py`
- `hipengine/generation/{muse_glimmer_gguf,qwen4_exp_gguf,nemochonk,gemma4_gguf,laguna_gguf,hy4_gguf,inkling2_gguf}.py`
- `hipengine/tokenization/{nemochonk,llama_dense,maple}.py`
- `tests/fixtures/qwen4exp_chat_template.jinja`
- `tests/fixtures/laguna_poolside_v1_template.json`
- `tests/fixtures/muse_glimmer/reasoning_mini.jinja`
- `worklog/entries/20261221T154721.501380Z-lhl-muse-reasoning-controls-41b188.md`
- `benchmarks/EXPERIMENTS.md` Muse Glimmer reasoning-off row (2026-12-22)
- Local GGUF templates inspected for Gemma 4, Qwen3.5, Qwen3.6, Qwen3.8-27B,
  Qwen4, Laguna, Inkling 2 Mini, and Muse Glimmer 1.0/1.5.
- `/models/NemoChonk-Nano-95B-A7B-Preview/README.md` and `tekken.json`
  (`model_settings_builder.reasoning_effort`).

External references:

- Mistral reasoning documentation:
  <https://docs.mistral.ai/inference/conversations/reasoning>
- `mistral-common` `ModelSettingsBuilder` reference:
  <https://mistralai.github.io/mistral-common/code_reference/mistral_common/tokens/tokenizers/model_settings_builder/>
- oMLX issue #6607 (NemoChonk effort aliasing):
  <https://github.com/jundot/omlx/issues/6607>
- Tencent Hy4 `finetune` README (Hy4 accepts only `no_think` and `high`):
  <https://github.com/Tencent-Hunyuan/Hy4/tree/main/finetune>
