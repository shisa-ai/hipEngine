---
status: current
owns: Audit and proposed plan for standard reasoning on/off/level controls across served chat models, the per-model mapping matrix, and the documentation scope.
---
# Reasoning controls across served models

Last updated: 2026-12-22

Status: **proposal for review.** The Muse Glimmer 1.5 fix landed in
`152dca026` (`fix: honor reasoning controls on Muse Glimmer 1.5`). No other
model's reasoning mapping has been changed yet. This document records the
current behavior, the capability evidence for each served chat model, the
proposed mapping, and the open decisions that need lead sign-off before
implementation.

This is a campaign/proposal record, not a binding contract. The durable
contract after approval should live in a reference document and in the model
cards, as described under [Documentation](#documentation).

## Problem

The OpenAI-compatible surface accepts several spellings of the same control:

- `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`
- `enable_thinking`: boolean
- `thinking` / `reasoning`: object or string forms, including `type`,
  `enabled`, and `effort`
- `chat_template_kwargs.reasoning_effort` and
  `chat_template_kwargs.reasoning_strength`

The server collapses these into a `_ThinkingControl`. Model-owned renderers
then receive `enable_thinking` and, depending on the renderer, either
`reasoning_effort` or `reasoning_strength`. That translation is currently
inconsistent across models: some models receive a value their template does not
understand, some silently ignore a level, some map `none` to a still-thinking
mode, and model-owned renderers receive `enable_thinking=False` when the client
sent no reasoning control at all.

## Current findings

### 1. Default when no control is sent

`_model_template_thinking_enabled()` returns `False` when `_ThinkingControl`
has neither an explicit `enabled` value nor any effort/budget field. The server
therefore calls every model-owned renderer with `enable_thinking=False` for an
ordinary request that did not ask about reasoning.

Effects by model:

- **Gemma 4**: renders the empty thought channel; thinking is off by default.
- **Qwen4-35B / Flash-Next**: renders `Reasoning effort is set to off.`; thinking
  is off by default.
- **Laguna S 2.1**: renders the pre-closed `</think>` marker; thinking is off by
  default.
- **Hy4 Flash**: renders `no_think`; thinking is off by default.
- **NemoChonk**: selects `reasoning_effort: "low"` instead of the model default
  `high`.
- **Muse Glimmer**: ignores `enable_thinking` and uses its template default, so
  its default happens to stay on.

Each of these models defaults to reasoning on in its own template or model
card. The server default must not override the model's default by omission.

### 2. Disable values collide with template validation

`_thinking_control_from_request()` sets `enabled=False` for `none`, `off`,
`disabled`, `disable`, `0`, `false`, `nothink`, and `no_think`, but leaves the
original `effort` string in place.

For a renderer with `chat_template_reasoning_effort = True` (currently
Qwen4Exp), the server passes both `enable_thinking=False` and
`reasoning_effort="none"`. Qwen4Exp's embedded template rejects that combination
as a conflict (`enable_thinking=false` with an effort other than `off`). The
request should disable thinking, not fail.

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

Gemma 4, Hy4, Qwen4Exp, Qwen3.5, Qwen3.6, Qwen3.8, and Maple do execute
thinking budgets through the sampler path.

## Capability evidence

| Model | Artifact / source evidence | Native reasoning control |
| --- | --- | --- |
| Muse Glimmer 1.5 | Embedded GGUF template (`reasoning_effort_map`); `hipengine/chat/muse_glimmer.py` | Numeric strength `low=8`, `medium=32`, `high=256`, `xhigh=512`; default `xhigh`; `0` disables |
| Muse Glimmer 30B | Legacy embedded template; `hipengine/chat/muse_glimmer.py` | Name directly (`low`, `medium`, `high`, `xhigh`); default `high`; `none` maps to `0` |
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
| Muse Glimmer 1.5 | `Reasoning strength: 0.` | `8` | `8` | `32` | `256` | `512` | `512` | `512` (`xhigh`) |
| Muse Glimmer 30B | `Reasoning strength: 0.` | `low` | `low` | `medium` | `high` | `xhigh` | `xhigh` | `high` |
| Qwen4-35B-A3B | `off` | `low` | `low` | `high` | `high` | `xhigh` | `xhigh` | `high` |
| Qwen3.8-Flash-Next | `off` | `low` | `low` | `medium` | `xhigh` | `xhigh` | `xhigh` | `xhigh` |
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

1. **Default to the model's own thinking default.** When no thinking control is
   present, pass a neutral/true value to model renderers instead of
   `enable_thinking=False`. Keep explicit disable controls as false. Muse should
   keep receiving its tri-state strength (unset means template default).
2. **Normalize disable before rendering.** If thinking is disabled, do not pass
   a conflicting non-`off` effort to a template. For Qwen4Exp, pass
   `enable_thinking=False` with either no effort or `off`; for Muse, pass
   strength `0`; for Hy4, pass `no_think`; for Gemma/Laguna, pass
   `enable_thinking=False`.
3. **Validate effort names centrally.** Accept the standard set above plus the
   existing numeric budget aliases. Reject unknown strings with HTTP 400
   `invalid_request` naming `reasoning_effort` and the supported values.
4. **Make conflicts explicit.** Decide whether `enable_thinking=false` plus a
   non-off `reasoning_effort` is a 400 or whether disable wins. The proposal is
   a 400 naming both fields, because silently discarding the effort hides a
   client mistake. Existing precedence for `thinking.type=none` over other
   fields can remain as a separate compatibility rule.
5. **Normalize per model before budget defaults.** Resolve standard aliases to
   the model's native level first, then apply the host thinking-budget table
   from the resolved level. This avoids e.g. `minimal` attaching a `low` budget
   on a model where `minimal` became `low`, or `medium` attaching a `medium`
   budget on Qwen4-35B where it became `high`.
6. **Declare budget capability accurately.** Set
   `supports_thinking_budget = False` on Inkling 2 unless thinking budgets are
   implemented there. Keep the existing false declarations on Laguna,
   LlamaDense, NemoChonk, and Muse.
7. **Return typed 400s from renderers.** Use a model-renderer request error
   (for example a typed `ChatRequestError` carrying the offending parameter) so
   template validation errors become `400 unsupported_parameter` /
   `invalid_request` rather than generic 500s.

## Open decisions for review

1. **NemoChonk disable behavior.** Proposed: HTTP 400 naming `low`, `high`,
   `max` and stating that NemoChonk has no off mode. Alternative: alias
   `none`/`off` to `low` for client compatibility (oMLX does this). The first
   follows the repository's "fail loudly instead of silent downgrade" rule.
2. **Qwen4-35B `medium`.** Proposed: map to `high`. Alternative: HTTP 400
   naming `low`, `high`, `xhigh`.
3. **Conflict precedence.** Proposed: HTTP 400 for
   `enable_thinking=false` plus a non-off effort. Alternative: disable wins
   (current server-side tendency) and the effort is dropped.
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
7. **Capabilities endpoint.** Optional follow-up: publish a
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
   - Muse: finish the typed-error and default-strength handling around the
     landed `152dca026` implementation.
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
- `hipengine/chat/muse_glimmer.py`, `hipengine/chat/qwen4_exp.py`,
  `hipengine/chat/gemma4.py`, `hipengine/chat/poolside_v1.py`
- `hipengine/generation/{muse_glimmer_gguf,qwen4_exp_gguf,nemochonk,gemma4_gguf,laguna_gguf,hy4_gguf,inkling2_gguf}.py`
- `hipengine/tokenization/{nemochonk,llama_dense,maple}.py`
- `tests/fixtures/qwen4exp_chat_template.jinja`
- `tests/fixtures/laguna_poolside_v1_template.json`
- Local GGUF templates inspected for Gemma 4, Qwen3.5, Qwen3.6, Qwen3.8-27B,
  Qwen4, Laguna, and Inkling 2 Mini.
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
