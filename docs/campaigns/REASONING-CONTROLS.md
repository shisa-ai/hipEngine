---
status: current
owns: Audit, decided policy and validation process for standard reasoning on/off/level controls across served chat models; per-model profiles, mapping matrix, verification status and documentation scope.
---
# Reasoning controls across served models

Last updated: 2026-12-22

Status by area (2026-12-22):

| Area | Status |
| --- | --- |
| Model-native reasoning controls | Implemented. Fixes from live probes and review: Qwen3.x template-opened `<think>` split (`48890ecbc`), JSON-object forcing inside open reasoning (`c44046545`), omission equal to the default level (`73ea92b15`), binary on budget (`8cf5c7eb5`) and its effort aliases (`b48d0b16b`), `allow_unbounded` as a cap modifier only (`8932bb020`), off-mechanism capability report (`2e24e9eef`) |
| Qwen4 live controls and route comparison | Probe and task battery done; ordinary prompts keep `greedy_speculative_mtp`, JSON keeps `grammar_greedy`. Published benchmark rows not rerun |
| Qwen3.6 budget consistency | Done: omission, `enable_thinking: true`, `on`/`enable`/`enabled`/`true` and explicit `high` install the same budget |
| Qwen3.6 deterministic generation | Fixed for the reported radix-cache history reproducer; see [Qwen3.6 history-dependent output](#qwen36-history-dependent-output) |
| Inkling 2 Mini | Channel parsing (`c71c6f82f`), off by template plus token suppression (`5aa3699fa`), native message grammar for JSON, choice, regex and tools (`98d0ac6fa`, `acfde764f`). Speculative (DSpark) grammar is refused explicitly |
| Muse 1.0 | Live mapping established as an engine-supported scale |
| NemoChonk | Live behavior and task battery checked; historical MTP rows remain at `low` |
| Qwen3.8-27B | Live probe ✅ after the MTP JSON-forcing fix |
| Gemma 4 | Live probe 7/7 at every control after the JSON fix and native tool-call parsing; `required` and named tool choice are unenforced (reported when violated) |
| Qwen3.8-Flash-Next | Live probe ✅ (7/7 at every control, no fix needed) |
| MTP thinking budget | `auto` policy: the budget is kept on MTP where the provider verifies it (Qwen4, Flash-Next), relaxed elsewhere; see [MTP thinking policy](#mtp-thinking-policy) |
| Hy4 | Live probe 7/7 at every control after three fixes (server start, own reasoning markers, `max` level) and native tool calls with an enforcing grammar |
| Laguna | Excluded by the lead; the local artifact is Q8_0 |

Follow-ups outside this campaign's gate: DSpark grammar; live streaming and
concurrent resident-row grammar isolation on Inkling; explicit multi-tool and
`parallel_tool_calls=false` live cases; malformed tool calls through HTTP;
forced-token support in the Gemma 4 runner, so `required` and named tool
choice can be enforced (Muse has the same gap).

This is a campaign record, not a binding contract. The durable contract lives
in a reference document and the model cards once each model is done; see
[Documentation](#documentation).

## What the Muse work taught us

The Muse bug was reported as "`enable_thinking=false` is ignored". The real
causes were broader, and they apply to every model here:

1. **The prompt was wrong before any mapping ran.** hipEngine rendered Muse
   1.5 with a hand transcription of the 1.0 template: wrong system identity
   and knowledge cutoff, no `commentary` recipient, a different tool section,
   and the strength line in the wrong place. Fixing the reasoning map on top
   of that would have left the model running on a prompt it was not trained
   on. Template parity comes first.
2. **A template value is not proof of behavior.** `Reasoning strength: 0.`
   looked like a natural off switch. On real weights it reasoned like `low`.
   Removing the reasoning channel from the prompt made it reason more. Only a
   live probe settles what a control does.
3. **Forcing an unsupported mode costs something.** Blocking the reasoning
   header at decode removed reasoning but stopped the model calling tools.
   Respect what the model supports; reject the rest.
4. **Real templates escape control tokens in user text.** Any server path
   that writes markers into message text (the media route did) breaks once
   the real template renders it. Pass structured parts instead.
5. **The template advertises output channels the parser must handle.** Muse
   1.5 sends progress updates to `commentary`; the old parser treated that as a
   malformed tool call and failed the request.

## Problem

The OpenAI-compatible surface accepts several spellings of the same control:

- `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`
- `enable_thinking`: boolean
- `thinking` / `reasoning`: object or string forms, including `type`,
  `enabled`, `effort` and `budget_tokens`
- `chat_template_kwargs.enable_thinking`, `chat_template_kwargs.reasoning_effort`,
  `chat_template_kwargs.reasoning_strength` and `chat_template_kwargs.thinking_budget`

The server collapses these into a `_ThinkingControl`. Model-owned renderers
then receive `enable_thinking` and, depending on the renderer, either
`reasoning_effort` or `reasoning_strength`. That translation is inconsistent
across models: some receive a value their template does not understand, some
silently ignore a level, some map `none` to a still-thinking mode, several
bypass their trained template, and most model-owned renderers receive
`enable_thinking=False` when the client sent no reasoning control at all.

## Policy

Decided 2026-12-22. These rules replace the "proposed" rules of the first draft.

1. **The model's own template and model card are the specification.** A
   model-owned renderer renders the embedded (or checkpoint) chat template; a
   hand transcription is only a fallback for an artifact without one. Native
   levels, the default, off support and system-prompt precedence come from
   that template and the vendor documentation, confirmed by a live probe.
2. **No control means the template default.** A request without any
   reasoning field renders exactly what HF `apply_chat_template` renders with
   no reasoning variables. Changing a model's current default is gated; see
   [Default changes](#default-changes).
3. **Standard levels round to the nearest native level, visibly.** Native
   names pass through. A standard name the model lacks resolves to the nearest
   native level, and the response reports the resolved level in its
   `hipengine` block. An off request never rounds to an on level.
4. **Off only where the model has it.** A model with a native off mode
   receives it. A model without one returns HTTP 400 naming the field, stating
   that the model has no off mode, and listing the supported levels.
5. **Contradictory controls are a 400.** Equivalent controls are accepted.
   Controls that disagree about on/off, or name different efforts, return 400
   naming both fields. An explicit disable is never silently re-enabled.
   Gufo implements the same rule.
6. **Errors name the field the client sent** (`thinking.effort`, not the
   normalized `reasoning_effort`). Renderer errors use `ChatRequestError`.
7. **Capability, not identity.** Supported levels come from the template
   (trial-render each standard name, as llama.cpp does) or from a generator
   declaration where the template does not validate. No per-model-name
   tables in dispatch code.
8. **No mapping claim without a live probe** on real weights through
   `hipengine serve`.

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
  is off by default. Their templates default to on (`high` / `xhigh`), as do
  llama.cpp and Gufo.
- **Laguna S 2.1**: renders the pre-closed `</think>` marker; thinking is off by
  default. The template default is on.
- **Hy4 Flash**: renders `no_think`; thinking is off by default. The model
  default is `high`.
- **NemoChonk**: selects `reasoning_effort: "low"` instead of the model default
  `high`.
- **Muse Glimmer**: leaves the effort unset. The 1.5 template defaults to
  `xhigh` unless system instructions already specify `Reasoning strength:`.
  Such instructions also override a request-level effort.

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
`512`; `reasoning_effort=none` plus `thinking: {enabled: true, effort: low}`
renders `8`. For `thinking.type=disabled` alone the server returns 400 but names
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
- **Hy4 Flash**: the upstream README lists `high` and `no_think`; the
  embedded GGUF template (nace-ai `Hy4-flash-GGUF@4ae9e2a451`) also validates
  `max`.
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
  Whether the hints change reasoning length at all is unmeasured.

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
while `soft_close_window` alone produced no cap or close tokens, and
`chat_template_kwargs.thinking_budget: "512"` returned 200 at the default
strength. A direct generator rejection test does not establish the HTTP
response for any of these.

### 5. A numeric effort in a nested field becomes `low`

The top-level `reasoning_effort` is schema-validated as a string (a number
returns 422). Nested fields are not: `_maybe_effort` converts any number up to
1024 to `low` (a budget-to-effort heuristic). Measured with the Muse 1.5 HTTP
test harness: `chat_template_kwargs.reasoning_effort: 512` and
`thinking.effort: 512` both render `Reasoning strength: 8.`, while the string
`"512"` renders `512`. A number in an effort field must either be rejected or
mean the same thing as its string form.

### 6. Jinja renderers outside Muse return 500 for template errors

The Qwen4Exp, Gemma 4 and Hy4 renderers turn the template's
`raise_exception` into a plain `ValueError`, which the server reports as 500.
Muse raises `ChatRequestError` (400 with `param`). Switch the others.

### 7. Several models do not render their trained template

Measured for Muse before `ab299ead0`; stated from code for the rest:

- **Qwen3.8-27B** and **Inkling 2 Mini**: generic Qwen-style renderer; the
  embedded templates (with native levels) are never reached.
- **Gemma 4**: the direct renderer defaults thinking on; the embedded template
  defaults off.
- **LlamaDense, Maple, Ornith, Qwen3.5, Qwen3.6**: generic ChatML renderer on
  the server path; parity with their embedded templates is unmeasured.

Each is the same class of defect as Muse. Parity is step zero for every model.

### 8. Muse Glimmer 1.0 accepts any strength string

The local 1.0 template (`Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`) reads
`reasoning_strength` directly, defaults to `high`, and has no map or
validation. hipEngine therefore passes any non-disable name through, so
`bogus` renders `Reasoning strength: bogus.`. The valid name set cannot come
from the template; it must come from the model card and a live probe.

**Resolved 2026-12-22**: names outside `low`/`medium`/`high`/`xhigh` return
400, and the live probe confirms that set; see
[Muse 1.0 probes](#muse-glimmer-10-probes).

### 9. `usage` omits reasoning tokens on plain answers

Through `hipengine serve` on Muse 1.5, a non-streaming answer with
`reasoning_content` returned `usage.completion_tokens_details.reasoning_tokens`
as null. The server fills it only on tool-call responses
(`_enrich_chat_tool_finish_details`). Clients that meter or cap reasoning get
nothing; the probe script falls back to counting reasoning characters.

## How to establish what a model supports

Run this per model. The output is the model's profile below and, once
implemented, a "Reasoning controls" section in its model card.

1. **Collect the sources.** Extract the chat template from the artifact
   (`scan_gguf(path).metadata["tokenizer.chat_template"]`, or the checkpoint's
   `chat_template.jinja` / tokenizer config). Read the vendor model card and
   reasoning docs. Note the artifact path and revision.
2. **Answer the profile questions from the template**, citing lines:
   - Which reasoning variables does it read (`enable_thinking`,
     `reasoning_effort`, `reasoning_strength`, others)?
   - Which values does it accept, and what does it do with others (raise,
     ignore, pass through)? Trial-render every standard name and every disable
     alias, as llama.cpp's capability probe does.
   - What is the default with no variable set?
   - Is there an off mode, and how is it expressed (variable, pre-closed
     block, prompt line)?
   - Can a system or developer message override the request-level control?
   - Does it replay earlier reasoning from history, and under what rule?
   - Which output channels or markers can the model emit (reasoning, tool
     calls, commentary or other recipients)?
   - Does it escape control tokens in user text, and how are media parts
     rendered?
3. **Prove render parity.** Our renderer's output must equal HF
   `render_jinja_template` byte for byte over the request matrix in
   [Tier A](#tier-a-render-parity-cpu). Fix parity before mapping.
4. **Check the comparators.** Send the same request bodies to llama.cpp
   (`/apply-template`, then generation) and, where it serves the family,
   Gufo. Record where they agree and where they do not, and why.
5. **Probe live.** Run `scripts/reasoning_controls_probe.py` through
   `hipengine serve` on the real weights ([Tier C](#tier-c-live-behavior-probe-gpu)).
   Levels must order reasoning length; off must give zero reasoning or a
   400; answers and tool calls must stay correct.
6. **Decide the mapping** from steps 2–5 under the [Policy](#policy), and
   record it in the profile with the evidence.
7. **Implement, test, document**: capability declarations or template-derived
   levels, Tier B tests, the model card section, and a
   `benchmarks/EXPERIMENTS.md` row for any rejected control candidate.

## Validation tiers

### Tier A: render parity (CPU)

For each model with a template, compare our renderer to
`transformers.utils.chat_template_utils.render_jinja_template` (available in
the therock environment, transformers 4.57.3) over:

- controls: none; each standard level; each disable alias;
  `enable_thinking` true and false;
- conversation shapes: single user turn; system or developer message,
  including one that sets its own reasoning level; tools (plain and, where
  supported, namespaced); assistant history with reasoning, tool calls and
  tool results; image parts; user text containing literal control tokens.

Pass: byte-identical prompts. Muse 1.5 passes on 12 cases (efforts × tools ×
two conversations).

### Tier B: HTTP contract (CPU)

Table-driven integration tests with a fake generator and the real template
(a local GGUF when present, otherwise a reduced fixture copied from it):

- status and `error.param` for every control, alias, conflict, unknown value,
  numeric value, and explicit budget field;
- the rendered marker or strength for each accepted control;
- parsed `reasoning_content`, `content` and `tool_calls` for each output
  channel, streaming and non-streaming, including markers split across
  chunks;
- media requests rendering native markers in place.

### Tier C: live behavior probe (GPU)

```bash
hipengine serve --model <artifact> --served-model-name <name> --port 8711
python3 scripts/reasoning_controls_probe.py --base-url http://127.0.0.1:8711 \
    --model <name> --levels <native levels, lowest first> --out <artifact.json>
```

Greedy, five prompts (fact, arithmetic, code, tool call, multi-turn with prior
reasoning) per control. Pass: reasoning length does not fall as the level
rises; off controls return 400 (no off mode) or give zero reasoning (native
off); answers and the tool call are correct at every accepted level; the
no-control run matches the template default. The script warns on the first
two. Record the result in the profile and the run in `benchmarks/EXPERIMENTS.md`
when it decides a mapping. About 5–15 minutes per model on gfx1151.

### Tier D: cross-engine

Run Tier C against llama.cpp (`--jinja`) and, where applicable, Gufo on the
same weights, and compare llama.cpp `/apply-template` output with ours for the
Tier A bodies. Differences are explained, not necessarily fixed: llama.cpp
passes `reasoning_effort` through unchanged and ignores `enable_thinking`
where a template does not read it, so it is a rendering reference, not an
error-policy reference.

### Tier E: quality gate on default changes

When a model's no-control behavior changes (see
[Default changes](#default-changes)), rerun its model-quality gate (gold-text
NLL and task battery) and any published benchmark rows measured with the old
default, and check which controls the bench and battery harnesses send.

The gold-text NLL gate (`scripts/quality_gate.py`) renders with
`enable_thinking=False` and compares production to strict on the same prompt,
so a change to the no-control default does not move it; it is not rerun for
default changes. Tier E status below therefore names its parts: task battery,
route comparison (sampler and MTP route per arm), and published rows.

## Comparators

| Comparator | Location | Use it for |
| --- | --- | --- |
| HF `render_jinja_template` | therock env, transformers 4.57.3 | Byte parity of rendered prompts |
| llama.cpp server | `~/llama.cpp/llama.cpp-hip` (`/apply-template`, `caps.reasoning_effort_levels`) | Rendering for the same request body; which levels a template accepts; parsed `reasoning_content` / `tool_calls` |
| Gufo | `~/gufo-src` @ `9cad139`, `src/cli/serve/openai_chat.cpp`, `src/models/qwen/chat_template.cpp` | Request semantics: 400 on on/off disagreement and on disagreeing efforts, unknown effort rejected, Qwen mapping `minimal`/`low`→`low`, `medium`→`medium`, `high`/`xhigh`/`max`→`xhigh`, default `xhigh` |
| Vendor model cards and docs | per model | Intended levels where the template does not validate (NemoChonk, Hy4, Muse 1.0) |
| Real-weight probe | `scripts/reasoning_controls_probe.py` | Whether a control does what the mapping claims |

## Watch for

- **Default changes are user-visible.** See [Default changes](#default-changes).
- **Server-written text.** Never pass markers inside message text to a
  template that escapes them. Server-inserted system messages (the
  grammar / `response_format` prompt is inserted at index 0) shift which
  message a template treats as the instructions, and where it looks for a
  system-set reasoning level.
- **System-prompt precedence.** Muse lets a `Reasoning strength:` line in the
  system prompt override the request. Check each template and document it.
- **Reasoning replay in history.** Templates differ on whether earlier
  reasoning is re-rendered (Gufo has a `preserve_thinking` option). Parity
  tests need multi-turn history with reasoning and tool calls.
- **Output channels.** Every channel or recipient the template advertises
  needs parser coverage, streaming included. Visible segments must not run
  together, and private reasoning must never reach `content`.
- **Speculative and MTP paths.** Check the reasoning parser's initial state
  and that budgets or forced tokens behave the same with drafting on.
- **Numeric values.** A number in an effort field must not change meaning
  (finding 5).
- **Shared-file contention.** `hipengine/server/api.py` is high-traffic;
  coordinate before large edits.

## Default changes

Policy 2 means a request without controls gets the template default. Today
that would switch Qwen4-35B, Qwen3.8-Flash-Next, Laguna and Hy4 from thinking
off to thinking on, and NemoChonk from `low` to `high`. This is the correct
parity fix, but it changes latency and output for every client that sends no
control, and existing benchmark and quality-gate numbers may have been
measured under the old default.

Before switching a model: check which controls `scripts/` bench and battery
harnesses send, run Tier E, and state the change in the changelog and model
card. Gemma 4 keeps off (its template default); its direct renderer changes to
match.

## Capability evidence

| Model | Artifact / source evidence | Native reasoning control |
| --- | --- | --- |
| Muse Glimmer 1.5 | Embedded GGUF template (`reasoning_effort_map`); model card; `hipengine/chat/muse_glimmer.py` | Strength `low=8`, `medium=32`, `high=256`, `xhigh=512`; default `xhigh`; no off mode; template raises on other values |
| Muse Glimmer 1.0 30B | Local `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` template | Reads `reasoning_strength` directly, default `high`; no map or validation. Live probe: `low` < `medium` < `high` < `xhigh`; no string disables reasoning |
| Qwen4-35B-A3B | Local Qwen4 GGUF template; `tests/fixtures/qwen4exp_chat_template.jinja` is the Flash-Next template | `xhigh`, `high`, `low`, `off`; default `high` |
| Qwen3.8-Flash-Next | `tests/fixtures/qwen4exp_chat_template.jinja`; local Qwen3.8-Flash-Next GGUF | `xhigh`, `medium`, `low`; `high` remaps to `xhigh`; default `xhigh` |
| Qwen3.8-27B | Local Qwen3.8-27B GGUF template | `low`, `medium`, `xhigh`; `high` remaps to `xhigh`; default `xhigh`; `enable_thinking=false` pre-closes |
| Qwen3.5 / Qwen3.6 | Local GGUF templates | `enable_thinking` only |
| NemoChonk | `/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json` `model_settings_builder`; checkpoint README; Mistral reasoning docs | `low`, `high`, `max`; default `high`; no off mode |
| Gemma 4 | Local Gemma 4 GGUF template; `hipengine/chat/gemma4.py` | `enable_thinking` only; template default false, hipEngine direct renderer default true |
| Laguna S 2.1 | Local Laguna GGUF template; `hipengine/chat/poolside_v1.py` | `enable_thinking` only; template default true |
| Hy4 Flash | Hy4 upstream `finetune` README and model card; embedded GGUF template; `hipengine/generation/hy4_gguf.py` | `reasoning_effort` `high`, `max` (template) or `no_think`; default `high` |
| Inkling 2 Mini | Local `Inkling-2-Mini-UD-Q4_K_M.gguf` template | Numeric effort map covering `none` through `max`; default `high` (`0.9`) |
| Generic Qwen-style path | `hipengine/server/api.py` `render_chat_prompt` | Pre-closed `<think>` for off; prompt hint plus host budget for levels |
| LlamaDense | Checkpoint ChatML template; `hipengine/tokenization/llama_dense.py` | Template may use `enable_thinking`; no effort scale |

External evidence used for the two non-template cases:

- Mistral reasoning documentation: `reasoning_effort` values are model-specific;
  Mistral Large 4 does not accept `none`, `minimal`, `xhigh`, or `max`, and
  always reasons. NemoChonk's checkpoint README lists only `low`, `high`, and
  `max`.
- Tencent Hy4 documentation: Hy4 accepts only `no_think` and `high`; other
  values raise an error. The GGUF's embedded template also accepts `max`.
- oMLX issue #6607 records the same NemoChonk aliasing problem: generic levels
  reached `[MODEL_SETTINGS]` unchanged. Its fix aliases off/minimal to `low`,
  which leaves reasoning on for `off`; this campaign rejects that.

## Model profiles

Status per tier: ✅ done, ⚠️ partial, ❌ not done, n/a. "From code" means read
from source or template, not measured.

### Muse Glimmer 1.5 (30B, UD-Q4_K_XL)

- **Template**: embedded GGUF template, rendered with Jinja since
  `ab299ead0`. Reads `reasoning_effort` (also bound as `reasoning_strength`);
  accepts `low`/`medium`/`high`/`xhigh` and raises otherwise; default
  `xhigh` (strength 512).
- **Off**: none. The reasoning recipient `self` is always offered.
- **System override**: a system or developer message containing
  `reasoning strength:` suppresses the request-level line (template rule,
  same in HF and llama.cpp).
- **History**: every assistant message's `reasoning_content` is replayed as a
  `to=self` message.
- **Output channels**: `self` (reasoning), `commentary` (visible progress
  updates), a tool name (ATEM call), `user` (final answer).
- **Escaping and media**: `<|` in user text becomes `< |`; typed image parts
  render `<|patch|>`. Vision is ready on real 1.5 weights: `19246c949` joins
  adjacent text parts before escaping, and `b0accc757` Lanczos-resizes images
  to the 28-pixel projector grid and 4,096-image-token cap (already-aligned
  images bypass resizing; both fixes are default-on). Verified through
  `hipengine serve` on gfx1151 with UD-Q4_K_XL and the matching projector at
  `reasoning_effort=low`: 64×64 red, 84×84 aligned control, split literal
  marker + 101×55 blue, mixed landscape/portrait, OCR on 357×99 (`MANGO 427`),
  and 512×512 blue all returned 200 with the expected answer.
- **Mapping (shipped)**: native names pass; `minimal`→`low`, `max`→`xhigh`;
  numeric strength strings map to their name; off aliases,
  `enable_thinking=false` and `thinking.type=disabled` return 400; unknown
  values return 400. The response's `hipengine.reasoning_controls` reports the
  requested effort and resolved level.
- **Live evidence** (gfx1151, greedy): see [Muse 1.5 probes](#muse-15-probes).
- **Status**: Tier A ✅ (12 cases vs HF); Tier B ✅ (levels, off, unknown,
  commentary, images, nested and numeric strengths, nested conflicts and
  equivalent spellings, every budget field, streaming commentary with
  reasoning and a tool call); Tier C ✅ (default, all four levels, off,
  tools); Tier D ❌; model card ❌.

### Muse Glimmer 1.0 (30B)

- **Template**: embedded GGUF template; writes `Reasoning strength: <value>.`
  for any string, default `high`. The render probe finds it permissive, so the
  declared set applies.
- **Mapping (shipped)**: `low`, `medium`, `high`, `xhigh`; `minimal`, `max`
  and off return 400 (decision 8).
- **Live evidence**: the model distinguishes exactly the declared four;
  `minimal`, `none` and `0` behave like `low`, and no string disables
  reasoning. See [Muse 1.0 probes](#muse-glimmer-10-probes).
- **Status**: Tier A ✅ (probe); Tier B ✅; Tier C ✅.

### Qwen4-35B-A3B

- **Template**: embedded; `xhigh`/`high`/`low`/`off`, default `high`; rejects
  `enable_thinking=false` combined with an effort (finding 2).
- **Mapping (shipped)**: `minimal`/`low`→`low`; `medium`→`high` (reported);
  `high`; `xhigh`/`max`→`xhigh`; off→`off`; default `high`. Omission now gets
  the `high` host budget, so it is the same request as explicit `high`.
- **Live evidence**: [Qwen4 probes](#qwen4-35b-probes). The default JSON-schema
  request failed until `c44046545` (JSON-object forcing ran inside the open
  reasoning block).
- **MTP and the host budget**: until the `auto` MTP thinking policy, the
  automatic MTP route relaxed the host budget, so on single requests the
  `high` cap was never enforced (the route comparison's "`high` + unbounded
  matches `high`" is that). Now the budget is kept on MTP
  (`processed_speculative_mtp`); see [MTP thinking policy](#mtp-thinking-policy).
- **JSON instruction wording**: the "Do not wrap it in Markdown or prose."
  sentence added for Gemma in `8be87cd67` lengthens Qwen4's reasoning on the
  route comparison's `json_schema` request from 62 to 190 tokens (82 → 210
  completion), with the same answer. Measured on one request on the
  `grammar_greedy` route: `2f6d61039` gives 82, while `8be87cd67` and later
  give 210. The grammar already forbids Markdown on this route. Not changed:
  one prompt is not enough to judge the instruction.
- **Status**: Tier A ✅ (12 cases vs HF); Tier B ✅; Tier C ✅; Tier E:
  task battery ✅, route comparison ✅; published rows not rerun.

### Qwen3.8-Flash-Next (Qwen4Exp)

- **Template**: `tests/fixtures/qwen4exp_chat_template.jinja`; `xhigh`,
  `medium`, `low`; `high`→`xhigh`; default `xhigh`; off via
  `enable_thinking=false`.
- **Mapping (shipped)**: `minimal`/`low`→`low`; `medium`; `high`/`xhigh`/`max`
  →`xhigh` (matches Gufo); off→`enable_thinking=false`, no effort; default
  `xhigh`. The capability report carries these levels and `off_mechanism:
  template`.
- **Artifact**: `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q4_K_XL`, four shards
  byte-identical (LFS SHA-256) to the historical revision `8bdc666`; MTP head
  SHA-256 `9db03a68…`, as recorded. The embedded template is byte-identical to
  `tests/fixtures/qwen4exp_chat_template.jinja`, so the parity and HTTP tests
  on that fixture cover this artifact.
- **Live, 2026-12-22** (gfx1151, `max_tokens` 2048): 7/7 at default, every
  level and both off controls, including JSON and tool calls; default, `high`
  and `xhigh` give identical outputs; reasoning orders `low` < `medium` <
  `xhigh` (median 143/154/180 chars). Held-out rate limiter at `max_tokens`
  8192: `low` 1760 and `medium` 1568 completion tokens (one sample each, not
  ordered); `xhigh` and default reasoned through all 8192 tokens without an
  answer, which exposed the MTP budget relaxation fixed by the
  [MTP thinking policy](#mtp-thinking-policy).
- **Status**: Tier A ✅ (fixture parity); Tier B ✅; Tier C ✅.

### Qwen3.8-27B

- **Template**: `low`, `medium`, `xhigh`; `high`→`xhigh`; default `xhigh`;
  `enable_thinking=false` pre-closes.
- **Live, 2026-12-22** (gfx1151, `Qwen3.8-27B-Q4_K_M.gguf` @`65ca473`,
  `max_tokens` 2048): the capability report carries the template's levels and
  template off. Default, `high` and `xhigh` give identical results; off gives
  0 reasoning. Easy probe prompts reason briefly at every level; on the
  held-out rate-limiter task completion grows `low` 1835 < `medium` 3508 <
  `xhigh` 3738 tokens.
- **Fixed**: the automatic MTP route relaxed the thinking budget, and with it
  the phase tracker that keeps JSON-object forcing out of the
  template-opened `<think>`; JSON was forced from the first token and failed
  the schema at every reasoning-on level. The budget is now kept for JSON
  forcing; the request stays on MTP (acceptance 0.59) and matches the
  non-MTP answer. Probe 6/7 → 7/7 per level.
- **Status**: Tier C ✅.

### NemoChonk

- **Controls**: `[MODEL_SETTINGS]` `reasoning_effort` `low`/`high`/`max`,
  default `high`; no off mode (`tekken.json`, README, Mistral docs).
- **Mapping (shipped)**: `minimal`/`low`→`low`; `medium`/`high`→`high`
  (reported); `xhigh`/`max`→`max` (reported); off→400; default `high`.
- **Live evidence**: `low` still reasons (median 126 chars); see
  [NemoChonk probes](#nemochonk-probes) and [Tier E](#tier-e-default-changes).
  No host thinking budget, so a long `high` reasoning run can use all of
  `max_tokens`.
- **Historical numbers**: published NemoChonk benchmark and MTP rows up to
  v0.10.1 (`176b9cefb`) were measured at the old default, `low`.
- **Status**: Tier B ✅; Tier C ✅; Tier E: task battery ✅; route comparison
  and published MTP rows not rerun (rows labeled as measured at `low`).

### Gemma 4

- **Template**: `enable_thinking` only; default off.
- **Live, 2026-12-22** (gfx1151, `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`
  @`c099eb48`, `max_tokens` 2048): binary, default off, off by template,
  `supports_thinking_budget: false`. Default and both off controls give 0
  reasoning; `low` and `high` turn it on identically.
- **Fixed**: JSON was refused with reasoning off (the runner rejects the
  JSON-object closer) but admitted with reasoning on (forcing is skipped
  inside reasoning), and the admitted answer was a Markdown-fenced block that
  failed validation. Gemma now declares no JSON closer, so JSON is admitted
  and validated after generation either way, and the `json_schema`
  instruction asks for no Markdown. Probe 5/6 → 6/6 at every control.
- **Tool calls** (added): the native `<|tool_call>call:NAME{...}<tool_call|>`
  form is parsed after generation; the `<|tool_response>` hand-off marker is
  dropped; history accepts OpenAI JSON-string arguments. Probe 7/7 at every
  control. Live: `auto`, reasoning on, parallel calls, streaming, `none`
  (HTML answer intact) and a tool-result follow-up are correct. `required`
  and a named function have no decode-time enforcement (the runner has no
  forced-token queue); the server states them in the system prompt and
  reports violations (`tool_required_not_satisfied`, `invalid_tool_call`).
  A general `required` prompt was still answered in prose, and a named
  `get_time` came with an extra `get_weather` call.
- **Capabilities**: the reasoning-controls block now reports
  `token_budget: false` and `budget_policy: prompt_hint_only`, matching
  `supports_thinking_budget: false`.
- **Status**: Tier C ✅ (text, JSON, choice, tools); forced tool choice
  outstanding (needs forced-token support in the Gemma runner).

### Laguna S 2.1

- **Template**: `enable_thinking` only; default on.
- **Current behavior**: no-control requests render the pre-closed `</think>`.
- **Mapping (shipped)**: any level→on; off→`enable_thinking=false`; default on.
- **Blocked**: the local `laguna-s-2.1-Q4_K_M.gguf` (2026-12-21) is a Q8_0
  requantization (`general.file_type` 7) that the resident path rejects at
  startup, so Tier C and Tier E did not run on this host.
- **Status**: Tier A ✅ (render probe); Tier B ✅; Tier C ❌; Tier E ❌.

### Hy4 Flash

- **Controls**: the embedded GGUF template (nace-ai
  `Hy4-flash-GGUF@4ae9e2a451`, `Hy4-flash-Q4_K_M`, 3 shards) validates
  `no_think`, `high` and `max`, default `high`; the upstream README lists only
  `high` and `no_think`. The template writes `reasoning_effort:<level>` into
  the system turn and ends the generation prompt with `<think:opensource>`
  (`<think:opensource></think:opensource>` for `no_think`).
- **Mapping (shipped)**: `minimal`–`high`→`high`; `xhigh`/`max`→`max`;
  off→`no_think`; default `high`. `max` was added after the live run showed
  the template accepts it; before, every level resolved to `high`.
- **Fixed (live, 2026-12-22)**:
  - `hipengine serve` could not start Hy4: the CLI defaulted to
    `--kv-storage bf16`, which Hy4's FP32 latent KV refuses. The CLI default is
    now `auto` (BF16 for dense KV, the model's own format otherwise). Qwen4
    under `auto`: same route, tokens and accepted drafts as under `bf16`.
  - The startup chat smoke then failed: the default `high` budget, clamped to
    the 1-token smoke, could not fit Hy4's close sequence and the server
    refused its own request. Server defaults now yield to a short
    `max_tokens`; an explicit budget still gets the 400 (`6008e787d`).
  - Hy4 reasons between the single special tokens `<think:opensource>` and
    `</think:opensource>`; the server only knew `</think>`. Every thinking
    response came back as content, and the forced close (`</think>`, three
    ordinary tokens on Hy4) did not end reasoning, so each row ran to the
    1024-token cap; JSON and choice failed at every thinking level (4/6).
    Targets now declare `thinking_close_marker`; the splitter knows Hy4's
    tags; Hy4 reports prompt-opened reasoning with `MarkerReasoningParser`.
- **Live** (gfx1151, greedy, `max_tokens` 2048): 6/6 at default, `high`,
  `max`, and both off controls; off gives 0 reasoning. Fact question: 47
  reasoning tokens, natural close, clean answer (was 1024 tokens to the cap).
  `max` reasons longer than `high` where the task needs it (code 536→619,
  JSON 253→847 reasoning tokens) and the same on short prompts.
- **Tool calls (2026-12-22)**: native parser and `hy4_tools` output grammar;
  JSON schema, regex and choice use the same grammar route. Live probe 7/7 at
  every control (tools were a 400 before). 24 tool, JSON and choice scenarios
  and two agent loops behaved as requested, the two named-function ones after
  a fix: Hy4 repeated the forced call (10 calls for 10 cities with reasoning
  off), so a named choice now admits one call. Per-token mask cost with 20 tools:
  0.04 ms median on the host CPU.
- **Status**: Tier A ✅ (the renderer is the embedded template); Tier B ✅
  (markers, `max`, off, budgets, short `max_tokens`, tools, grammar); Tier C ✅
  (text, JSON, choice, tools).

### Inkling 2 Mini

- **Template**: numeric effort map `none`(0.0) through `max`(0.99), default
  `high` (0.9); `xhigh` and `max` render the same prompt (`xhigh`→`max`).
- **Mapping (shipped)**: native levels pass; off→`none`; budgets 400.
- **Live evidence**: [Inkling probes](#inkling-2-mini-probes). `none` is only a
  hint: the model still opened its thinking channel on 6/6 prompts. Off now
  also suppresses `<|content_thinking|>` (`5aa3699fa`) and gives 0 reasoning.
  The thinking channel was returned as content until `c71c6f82f`.
- **Off mechanism**: template `none` plus token suppression; capabilities
  report `off_mechanism: template_and_token_suppression`,
  `native_off_guaranteed: false` (`2e24e9eef`).
- **Constrained output** (`98d0ac6fa`): JSON schema, regex, choice and tool
  calls run through an `inkling2_messages` llguidance grammar in the model's
  message framing, with reasoning on or off. Live: all probe requests 200;
  tool calls at every level; JSON valid with reasoning off. With reasoning
  off and `tool_choice=auto` the model answers in text rather than calling;
  `required` and named choice call the tool.
- **Status**: Tier A ✅ (HF parity); Tier B ✅; Tier C ✅.

### Generic path: Qwen3.5, Qwen3.6, Ornith, Maple, LlamaDense

- **Qwen3.5 / Qwen3.6 GGUF**: render the embedded template (binary); the
  completion starts inside `<think>` and is split by `ChatMLThinkReasoningParser`
  (`48890ecbc`). Levels are host budgets only; reasoning on without a
  level (omission or `enable_thinking=true`) uses the `high` budget
  (`8cf5c7eb5`). See [Qwen3.6 probes](#qwen36-35b-probes).
- **Current behavior (others)**: pre-closed `<think>` for off; levels are
  prompt hints plus host budget defaults; unknown values become "concise".
- **Decided**: keep the generic renderer only where Tier A parity with the
  model's embedded template passes; otherwise render the template. Reject
  unknown effort names. Probe whether hints change reasoning length; if they
  do not, levels on this path are budget-only and documented as such.
- **Status**: Tier A ❌; Tier B ❌; Tier C ❌.

## Muse 1.5 probes

Real weights: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, gfx1151, greedy.

**Off candidates** (2026-12-22, in-process `LLM.generate_detailed`, prompts
rendered from the real template, max 512 tokens; reasoning tokens per prompt
over fact/arith/code/tool/multi-turn):

| Variant | Reasoning tokens | Notes |
| --- | --- | --- |
| Default (`xhigh`, 512) | 114–414 | All correct; tool prompt `self`→`commentary`→`get_weather` |
| `low` (8) | 5–70 | All correct |
| `Reasoning strength: 0.` | 9–64 | Same as `low`; not off |
| No strength line, no `self` recipient | 52–310 | More than `low`; not off |
| Block `=self` header token at decode | 0 | Plain answers correct; tool prompt answered "can't check" instead of calling the tool |

Conclusion: no supported off mode; off returns 400. Recorded in
`benchmarks/EXPERIMENTS.md`.

**Levels through `hipengine serve`** (`scripts/reasoning_controls_probe.py`):
2026-12-22, max 2048 tokens, five prompts per control. Reasoning is median
characters of `reasoning_content` (per-prompt completion tokens in brackets).

| Control | Status | Reasoning chars (median) | Completion tokens per prompt | Correct | Median s |
| --- | --- | --- | --- | --- | --- |
| none (default) | 200 | 791 | 332, 243, 456, 182, 206 | 5/5 | 17.8 |
| `low` | 200 | 192 | 57, 73, 111, 72, 42 | 5/5 | 5.5 |
| `medium` | 200 | 542 | 242, 159, 324, 90, 144 | 5/5 | 11.7 |
| `high` | 200 | 791 | 325, 245, 452, 158, 206 | 5/5 | 17.9 |
| `xhigh` | 200 | 791 | 332, 243, 456, 182, 206 | 5/5 | 17.7 |
| `enable_thinking=false` | 400 (`param=enable_thinking`) | – | – | – | – |
| `reasoning_effort=none` | 400 (`param=reasoning_effort`) | – | – | – | – |

Levels order reasoning length; `high` and `xhigh` are nearly identical on
these short prompts (a harder battery is needed to separate them); the default
matches `xhigh` token for token; the tool call was made at every level.

## Live probes, 2026-12-21/22

Host gfx1151, `hipengine serve`, greedy, `scripts/reasoning_controls_probe.py`
(fact, arithmetic, code, tool call, JSON schema, guided choice, multi-turn).
Artifacts: `benchmarks/results/2026-12-22-gfx1151-reasoning-controls-*.json`.
"Correct" is the probe's check; reasoning is the median of
`reasoning_content` characters.

### Qwen3.6-35B probes

`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (the MTP GGUF), `max_tokens` 2048, before `c44046545`.

| Control | Reasoning chars | Correct | Failures |
| --- | --- | --- | --- |
| default (on) | 717 | 5/7 | code: length (no host budget); JSON: schema echoed in the open block |
| `low` (host cap 512) | 800 | 7/7 | |
| `high` (host cap 16384) | 743 | 7/7 | |
| `enable_thinking=false` | 0 | 7/7 | |
| `reasoning_effort=none` | 0 | 7/7 | |

### Qwen4-35B probes

Qwen4-35B-A3B UD-Q4_K_XL (served from the shard directory), `max_tokens` 4096.

| Control | Reasoning chars | Correct | Failures |
| --- | --- | --- | --- |
| default (`high`) | 86 | 6/7 | JSON: length; JSON inside the reasoning block, then U+3000 to the limit |
| `low` | 27 | 7/7 | |
| `high` | 86 | 7/7 | |
| `xhigh` | 86 | 7/7 | |
| `enable_thinking=false` | 0 | 7/7 | |
| `reasoning_effort=none` | 0 | 7/7 | |

After `c44046545`, default JSON-schema, guided choice, tool call and fact
match explicit `high` token for token (JSON: 82 tokens, valid object; tool:
`tool_calls`). After `73ea92b15`, default and `high` are identical on all
seven prompts.

Qwen3.6 after `c44046545` (`max_tokens` 2048): default JSON-schema
`{"capital":"Tokyo","population_millions":125.7}` (1103 tokens), choice `no`,
tool call made; default code still stops at the length limit, because a
binary template's omission (like `enable_thinking=true`) installs no host
budget while explicit levels do.

### Inkling 2 Mini probes

`Inkling-2-Mini-UD-Q4_K_M.gguf`, `--kv-storage auto`, `max_tokens` 2048. Until
`98d0ac6fa`, tool prompts returned 400 (no tool-call constraint on this
generator).

| Control | Before `c71c6f82f` | After |
| --- | --- | --- |
| default, each level | 4/6; 0 reasoning chars (thinking returned as content; JSON and choice failed validation) | 6/6 at every level; median 194–428 chars |
| `none` / `enable_thinking=false` | thinking text in content | 4/5, median 234 reasoning chars: effort 0 still reasons |
| same, after `5aa3699fa` | | 4/5, 0 reasoning chars; "is 91 prime" answers "yes" |
| all controls, after `98d0ac6fa` (grammar) | | 35/35 HTTP 200; 31/35 probe-correct. Default/`low`/`high` 7/7 including tool calls and JSON. Each off alias 5/7: 0 reasoning, JSON valid; the misses are `tool_choice=auto` answered in text (allowed) and "is 91 prime" → yes (a valid choice, wrong answer). The grammar enforces the output language, not answer quality. Off with `required` or named tool choice calls the tool |

### Muse Glimmer 1.0 probes

`Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`, `max_tokens` 4096.

| Control | Reasoning chars | Correct |
| --- | --- | --- |
| default (`high`) | 508 | 7/7 |
| `low` | 228 | 7/7 |
| `medium` | 285 | 7/7 |
| `high` | 508 | 7/7 |
| `xhigh` | 526 | 7/7 |

Raw renders through `/v1/completions` (fact, arithmetic, code; `self`
channel characters): `low` 145/220/214, `minimal` 145/220/188, `none`
145/221/220, `0` 145/221/188, `banana` 312/355/724, `high` 627/432/1368,
`max` 592/419/1071, `xhigh` 794/646/1420. Undeclared names fall onto the
declared ones or between them; none disables reasoning.

### NemoChonk probes

`/models/NemoChonk-Nano-95B-A7B-Preview`, `--max-context-tokens 10240`,
`max_tokens` 4096.

| Control | Reasoning chars | Correct |
| --- | --- | --- |
| default (`high`) | 134 | 7/7 |
| `low` | 126 | 7/7 |
| `high` | 134 | 7/7 |
| `max` | 296 | 7/7 |

## Tier E: default changes

Task battery: `scripts/qwen4exp_http_task_quality_gate.py` (18 cases: 6 code,
6 general English/Japanese, 6 mixed), `max_tokens` 8192, greedy, gfx1151,
`hipengine serve`. The historical arm adds the old default with
`--request-json`. Code answers were scored by running each answer's own tests;
prose answers were read for correctness and language compliance. Artifact:
`benchmarks/results/2026-12-22-gfx1151-reasoning-defaults-task-battery.json`.

| Model | Arm | Completed | Code self-tests | Prose review | Wall time | Completion tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | default `high` | 18/18 | 3/6 | all on task; one ja reply has a stray Chinese token, self-corrected | 22.5 min | 61,072 |
| Qwen4-35B-A3B | historical off | 18/18 | 6/6 | all on task; shorter (one review answered with a translation only) | 7.5 min | 20,190 |
| NemoChonk | default `high` | 17/18 (1 length: 8191 reasoning tokens) | 5/5 answered | comparable | 21.3 min | 47,138 |
| NemoChonk | historical `low` | 18/18 | 6/6 | comparable | 11.6 min | 27,737 |

The three Qwen4 `high` self-test failures are in the model-written tests, not
the requested functions: a pipe-escaping test contradicts the answer's own
padding test, a rate-limiter test disagrees with its window boundary, and a
test helper misses `typing.Sequence`. Rerunning the Qwen4 default arm after
`73ea92b15` (omission gets the `high` host budget) gave byte-identical answers
on all 18 cases; no case reached the budget.

### Route comparison

`73ea92b15` and `8cf5c7eb5` give the default a host budget, which is a
sampler-policy change, not only a template one. Four arms per model (default,
explicit native default, the same with `allow_unbounded`, off), four battery
prompts plus one JSON-schema prompt, `max_tokens` 8192. Artifact:
`benchmarks/results/2026-12-22-gfx1151-reasoning-default-routes.json`.

| Model | Arm | Route, ordinary prompts | Route, JSON schema | MTP | Output vs explicit default | Decode tok/s (4 prose/code prompts) |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B | default | `greedy_speculative_mtp` | `grammar_greedy` | used, acceptance 0.41–0.78 | same lengths, prefixes and acceptance | 44.6–73.3 |
| Qwen4-35B | explicit `high` | same | same | same acceptance | — | 44.8–71.0 |
| Qwen4-35B | `high` + unbounded | same | same | same acceptance | same lengths, prefixes and acceptance | 43.1–66.2 |
| Qwen4-35B | off | same | same | used, different acceptance | different sequences | 37.4–65.4 |
| Qwen3.6-35B | default | `processed_argmax` | `processed_argmax` | not promoted (auto) | identical token hashes once the server history matches (see below) | 51.8–55.0 |
| Qwen3.6-35B | explicit `high` | `processed_argmax` | `processed_argmax` | not promoted | — | 49.2–51.7 |
| Qwen3.6-35B | on + unbounded | `processed_argmax` | `processed_argmax` | not promoted | same lengths and prefixes | 48.4–50.4 |
| Qwen3.6-35B | off | `greedy_fast` | `processed_argmax` | not promoted | different sequences | 46.5–52.2 |

The Qwen4 artifact stores completion lengths, answer prefixes and acceptance,
not generated-token hashes: it supports the identity reading without proving it
token for token. The host budget changes neither Qwen4's route nor its MTP
acceptance. On Qwen3.6, reasoning-on requests take host-processed
`processed_argmax` where ordinary reasoning-off requests take `greedy_fast`,
with no obvious throughput collapse in this small sample; the arms generated
different sequences, so this is not a per-token cost measurement. The
unbounded arm still takes `processed_argmax`, because it keeps the answer
reserve and close tracking: it does not isolate the cost of no host reasoning
enforcement.

### Qwen3.6 history-dependent output

In the route comparison the Qwen3.6 default arm differed from explicit `high`
on all five prompts (completion tokens 3605/3970, 2396/2133, 708/762,
4560/3654, 1103/1282). That is not the reasoning control. Replayed on a fresh
server with generated-token hashes (`hipengine serve`, gfx1151, Qwen3.6
UD-Q4_K_M, greedy, `max_tokens` 8192; artifact
`benchmarks/results/2026-12-22-gfx1151-qwen36-history-determinism.json`):

- The first five full requests (the default arm) reproduce the first set of
  outputs. Every later request, explicit `high` and default alike, gives the
  second set, hash for hash. Default equals `high` within one server state.
- The output switches once the radix prefix cache holds a fifth completed
  source. Repeating one prompt never switches it, and three distinct prompts
  did not. Requests stay in slot 0 of one pooled session; no request hits the
  cache (`eligible: false`, `prompt_too_short`), but the cache reports 5
  resident entries and 34 pinned pages after the switch.
- With `--prefix-cache off` the switch does not happen: after the same five
  requests the code prompt reproduces its first output exactly.
- Reasoning-off first-token logprobs at `max_tokens` 24 stay bit-identical
  after the switch. At `max_tokens` 8192 they move by 0.004–0.025 nats at
  token 0 and up to 0.16 within 24 tokens, while on a fresh server 24 and 8192
  are bit-identical.

**Resolution.** Evicting a retained prefix left a gap in the next allocation.
For short prompts, that gap selected a different prefill executor even on a
cache miss. `a78dbe62f` made the executor independent of placement when a
BF16 gather is available. Related fixes removed scratch overlap, waited for
startup smoke before publishing readiness, and aligned the processed-argmax
miss tail with packed prefill on hits. In the [follow-up replay](../../benchmarks/results/2026-12-22-gfx1151-prefix-history-determinism.json),
no probe fingerprint changed and all five full outputs matched between
default and `high`. This comparison holds the schedule fixed; it does not
establish identity across different decode batch widths.

Before these fixes, Qwen3.8-27B (same generator family) showed the same dependence on its JSON
path: fresh-server probes on two code versions agree on all 49 rows, while
the JSON rows of an earlier run on a server with prior requests differ
(still valid, different numbers and lengths).

### MTP thinking policy

The MTP `hint` policy (default since `a2feff565`, 2026-08-21) relaxed the host
budget for every request on the raw-argmax MTP route, which is the automatic
route for single Qwen4 and Flash-Next requests. Its premise was that keeping the
budget meant leaving MTP. The Qwen4Exp MTP provider now verifies processed
targets with `thinking_budget` itself, so that premise no longer holds there.
Artifact: `benchmarks/results/2026-12-22-gfx1151-mtp-thinking-policy.json`
(gfx1151, `hipengine serve`, greedy).

| Model | Case | `hint` | `hard` |
| --- | --- | --- | --- |
| Flash-Next | 3 held-out prompts, default level, below the cap | `greedy_speculative_mtp`; 37.8 / 36.2 / 8.6 s | `processed_speculative_mtp`; same reasoning and content hashes, same accepted drafts; 36.3 / 35.7 / 8.5 s |
| Flash-Next | rate limiter, `xhigh`, `max_tokens` 8192 | 8192 reasoning tokens, no answer, 311 s | closes at 4096, 623-token answer, 160 s |
| Flash-Next | rate limiter, `xhigh`, `max_tokens` 30000 | 28,441 reasoning tokens, answers; 25.5 tok/s | reasoning is an exact prefix of `hint`'s; closes at the 25,904 cap and answers; 25.3 tok/s |
| Qwen3.8-27B | 2 held-out prompts below the cap | `greedy_fast` sampler on MTP; 7.3 / 61.9 s | identical output, host `processed_argmax` on MTP; 9.8 / 84.3 s |

The 27B serves a budget through host processing, which costs 16–36% wall
time, so one global default would trade speed for enforcement there. The new
default, `auto`, is `hard` where the loaded provider declares processed
verification of `thinking_budget` and `hint` elsewhere; an explicit `hint` or
`hard` is honored. A greedy request whose only processor is the budget is
planned as `processed_argmax` for such a provider, which its automatic plan
admits. Before/after with the final code:

- Flash-Next default requests stay on MTP with the budget kept; the three
  below-cap prompts are token-identical to before (38.6 / 36.0 / 8.9 s), and
  the rate limiter at 8192 now answers (623 tokens, 172 s, was 316 s with no
  answer). All 49 probe rows unchanged.
- Qwen4 (fresh servers, HEAD vs final, four route-comparison prompts):
  identical completion tokens, accepted drafts and answer heads;
  throughput 80.7/77.1, 44.0/44.8, 47.8/47.3, 61.7/59.6 tok/s (HEAD/final,
  cross-process); within the final server explicit `hint` ran 67.2, 43.4,
  47.2, 58.7. No consistent cost in either direction.
- Qwen3.8-27B: fresh-server probes on HEAD and final are identical on all 49
  rows; it still resolves to `hint` and `greedy_fast`.
- Flash-Next policy matrix (final code, fresh server; generated-token
  hashes):

  | Case | `auto` | explicit `hint` | explicit `hard` |
  | --- | --- | --- | --- |
  | Cold first request, then 2 warm repeats | identical token hashes, accepted drafts and route (`processed_speculative_mtp`), 27.5 / 28.5 / 29.1 tok/s | — | — |
  | Below cap: summary, incident checklist | same token hashes and accepted drafts in all three; 26.9 / 27.5 tok/s | `greedy_speculative_mtp`; 26.7 / 28.2 | 25.6 / 28.5 |
  | Cap-binding: rate limiter, `max_tokens` 6144 | closes at 3072, answer runs to `length`; 28.0 tok/s | 6144 reasoning tokens, empty content; 26.4 | identical to `auto`; 28.7 |
  | `json_object` | grammar route (no MTP), budget kept, valid JSON | 400 naming the blocking controls | 400 |
  | Tool call (`auto`) | grammar route (no MTP), correct call | 400 | 400 |

  JSON and tool requests on Flash-Next run on the llguidance grammar route,
  which MTP does not serve, so the policy does not apply to them; an explicit
  MTP request for them fails with the named controls.

Reading: on this battery the reasoning defaults cost 1.8–3× wall time and
tokens with no measured quality gain. The defaults follow the lead's decision
(template default); the cost belongs in release notes and model cards.

## Decisions

Approved by the lead 2026-12-22.

1. **NemoChonk off**: HTTP 400 naming `low`, `high`, `max`; no alias to `low`.
2. **Qwen4-35B `medium`**: maps to `high`, reported in the response's
   `hipengine` block.
3. **Conflicting controls**: HTTP 400 naming both fields, including nested
   conflicts. Equivalent controls are accepted.
4. **Qwen3.8-27B**: model-owned renderer from the embedded template, gated on
   Tier A and Tier C.
5. **Inkling 2 Mini**: model-owned renderer from the embedded template;
   declare thinking budgets unsupported.
6. **LlamaDense / Maple / Ornith**: keep the generic renderer only where Tier A
   parity with the embedded template passes.
7. **Gemma 4 default**: the template default (off); the direct renderer
   changes to match. General rule: no control means the template default
   (Policy 2), subject to [Default changes](#default-changes).
8. **Muse Glimmer 1.0**: probe first; until then reject names outside the
   model card's set.
9. **Capabilities endpoint**: publish a `reasoning_controls` block per loaded
   model in `GET /v1/hipengine/capabilities` (native levels, standard-name
   resolution, off support, default, budget support, system-override rule).

## Server-level changes

1. **Preserve omission.** Keep unset, enabled and disabled distinct until the
   model adapter selects its default. Do not pass `None` to a template that
   distinguishes an undefined variable from a supplied value.
2. **Normalize disable before rendering.** For Qwen4Exp, pass
   `enable_thinking=False` without an effort. For Hy4, use `no_think`; for
   Gemma/Laguna, use `enable_thinking=False`. Keep Muse's and NemoChonk's 400.
3. **Validate efforts by capability.** Derive native levels from the template
   (trial render) or a generator declaration. Accept standard names and their
   resolved aliases; reject unknown values with 400 naming the submitted field
   and the supported values. Reject or string-normalize numeric efforts in
   nested fields (finding 5).
4. **Reject conflicts.** 400 naming both fields when controls disagree about
   on/off or name different efforts; check nested aliases before merging.
5. **Normalize per model before budget defaults.** Resolve the native level
   first, then apply the host thinking-budget table from the resolved level.
6. **Declare budget capability accurately and enforce it at the boundary.**
   Set `supports_thinking_budget = False` on Inkling 2. When it is false,
   reject explicit budget fields (including standalone hints and
   `chat_template_kwargs.thinking_budget`) with a parameter-specific 400 before
   building sampling parameters.
7. **Preserve error attribution.** Carry the source field through
   normalization; reuse `ChatRequestError` (`hipengine/chat/errors.py`) in
   every Jinja renderer (finding 6).
8. **Report the resolved level** in the response's `hipengine` block whenever
   a standard name was rounded.
9. **Report reasoning usage** in `usage.completion_tokens_details.reasoning_tokens`
   on every response with reasoning, not only tool calls (finding 9).

## Implementation plan

0. **Parity harness.** A Tier A test helper that renders a request matrix
   through our renderer and HF for any model with a local template; skip when
   the artifact is absent. Run it on every model first and record results in
   the profiles.
1. **Renderers.** Model-owned renderers from the embedded template for
   Qwen3.8-27B and Inkling 2; Gemma 4 direct-renderer default; generic-path
   parity fixes found in step 0.
2. **Server normalization** (Server-level changes 1–8), with the
   capability-declared or template-derived level set per model.
3. **Per-model adapters** as in the profiles.
4. **Tests.** Tier B for every model.
5. **Probes.** Tier C per model; Tier D for at least one model per template
   family; EXPERIMENTS rows for rejected candidates.
6. **Default changes** behind Tier E, one model at a time.
7. **Capabilities endpoint and documentation.**

## Documentation

After a model passes its tiers:

- **`docs/reference/REASONING-CONTROLS.md`** (status `current`): request-field
  precedence, standard level set, resolution and conflict rules, 400 rules,
  and the per-model matrix. Link it from `docs/API.md` and `docs/MODELS.md`.
- **Model cards**: a "Reasoning controls" section per model with the profile
  answers, the mapping, and the probe result (date, artifact, host). Existing
  cards: `MODEL-GEMMA4.md`, `MODEL-NEMOCHONK.md`, `MODEL-QWEN4-35B-A3B.md`,
  `MODEL-INKLING2-MINI.md`. New cards at minimum for Muse Glimmer (1.0 and
  1.5) and Qwen3.8-27B; compact cards for Laguna S 2.1, Hy4 Flash,
  Qwen3.5/3.6, Ornith, Maple and dense Llama if the lead wants full coverage.
- **`docs/MODELS.md`**: a reasoning-controls column or section pointing to the
  reference matrix.
- **`docs/API.md`**: replace the Qwen-centric reasoning paragraphs with a
  pointer to the reference contract and the model-specific exceptions.

## Evidence index

Local code, fixtures and tools:

- `hipengine/server/api.py`: `_thinking_control_from_request`,
  `_model_template_thinking_enabled`, `_maybe_effort`,
  `_render_chat_prompt_with_model_protocol`, `_THINKING_EFFORT_DEFAULTS`
- `hipengine/chat/muse_glimmer.py`, `hipengine/chat/errors.py`,
  `hipengine/chat/qwen4_exp.py`, `hipengine/chat/gemma4.py`,
  `hipengine/chat/poolside_v1.py`
- `hipengine/generation/{muse_glimmer_gguf,qwen4_exp_gguf,nemochonk,gemma4_gguf,laguna_gguf,hy4_gguf,inkling2_gguf}.py`
- `hipengine/tokenization/{nemochonk,llama_dense,maple}.py`
- `scripts/reasoning_controls_probe.py`
- `tests/fixtures/qwen4exp_chat_template.jinja`,
  `tests/fixtures/laguna_poolside_v1_template.json`,
  `tests/fixtures/muse_glimmer/reasoning_mini.jinja`
- `tests/test_unit_muse_glimmer_chat.py`,
  `tests/test_integration_server_muse_chat.py`
- `worklog/entries/20261221T154721.501380Z-lhl-muse-reasoning-controls-41b188.md`
- `benchmarks/EXPERIMENTS.md` Muse Glimmer reasoning-off row (2026-12-22)
- Local GGUF templates inspected for Gemma 4, Qwen3.5, Qwen3.6, Qwen3.8-27B,
  Qwen4, Laguna, Inkling 2 Mini, and Muse Glimmer 1.0/1.5.
- `/models/NemoChonk-Nano-95B-A7B-Preview/README.md` and `tekken.json`
  (`model_settings_builder.reasoning_effort`).
- `~/llama.cpp/llama.cpp-hip`: `common/jinja/caps.cpp`
  (`caps_apply_reasoning_effort`, level probe), `tools/server` `/apply-template`.
- `~/gufo-src` @ `9cad139`: `src/cli/serve/openai_chat.cpp`
  (`AssignReasoningEnabled`, `AssignReasoningEffort`),
  `src/models/qwen/chat_template.cpp` (`ResolveQwenChatOptions`).

External references:

- Mistral reasoning documentation:
  <https://docs.mistral.ai/inference/conversations/reasoning>
- `mistral-common` `ModelSettingsBuilder` reference:
  <https://mistralai.github.io/mistral-common/code_reference/mistral_common/tokens/tokenizers/model_settings_builder/>
- oMLX issue #6607 (NemoChonk effort aliasing):
  <https://github.com/jundot/omlx/issues/6607>
- Tencent Hy4 `finetune` README (Hy4 accepts only `no_think` and `high`):
  <https://github.com/Tencent-Hunyuan/Hy4/tree/main/finetune>

## Native setup vs hipEngine engine-level controls

Two layers with different jobs:

| Layer | Owns | Examples |
| --- | --- | --- |
| Model native setup | What the model was trained to understand | Template variables, native effort names, default mode, off mode, system-prompt precedence, reasoning replay, output channels |
| hipEngine engine-level controls | Decode-time enforcement or steering layered on top | Tokenized thinking budget (hard cap, soft-close bias, forced close sequence, EOS suppression, answer reserve), effort-derived defaults, `logit_bias`, `suppress_token_ids`, `min_tokens`/EOS policy, stops, forced tokens, grammar/tool constraints |

The native setup is the default and primary contract. No control means the
template default; standard names resolve to native levels; off exists only
where the model has it. Engine-level controls are optional and apply only when
requested, or as effort-derived defaults on models whose generator declares
`supports_thinking_budget=True`. They do not change the native mapping by
default.

Engine-level controls also cannot manufacture a native mode. Forced close or
logit suppression on a model with no off mode is not an off mode: the Muse 1.5
probe showed that blocking the `=self` header removed reasoning but also
stopped the tool call. Current policy is therefore HTTP 400 for unsupported
off, not a silent engine-side workaround. `supports_thinking_budget` is false
on Laguna, LlamaDense, NemoChonk and Muse (Inkling 2 must declare it false);
explicit budget fields on those models must return a parameter-specific 400
before sampling rather than being partially applied.

Mechanically, the shared `ThinkingBudgetState` tracks reasoning/answer tokens
and close-sequence progress. `soft_close_window` adds a positive sparse logit
bias ramp to the first close token before the hard cap; the hard cap queues and
forces the full close sequence; EOS is masked during reasoning/closing; and
`min_answer_tokens` reserves room for the final answer. General `logit_bias`
is an additive token-id map, `suppress_token_ids` sets logits to `-inf`, and
`min_tokens`/EOS suppression is separate. The native GPU sampler supports
`logit_bias`, penalties, `suppress_token_ids` and `min_tokens`; a thinking
budget is currently a native-sampler blocker and runs on the host or
processed-argmax path. Token-string bias keys are not lowered.

## Implementation record (2026-12-22)

Implemented on the default path:

- Shared capability/resolution module `hipengine/chat/reasoning.py`:
  standard level order, nearest-native rounding (upward on ties), binary
  collapse, numeric strength aliases, off rules, strict model-card sets for
  Muse Glimmer 1.0, and per-model capability descriptions.
- Model-owned renderers/specs for Qwen4/Qwen3.8, Qwen3.5/3.6, Gemma 4,
  Laguna, Hy4, Inkling 2, NemoChonk, and Muse Glimmer; Gemma 4 now follows the
  template default (off) and declares thinking budgets unsupported. The Qwen4,
  Gemma 4, Laguna, and Hy4 direct renderers preserve omission and pass the
  resolved control.
- Server normalization: conflict checks across top-level and nested controls
  with both fields named; source-field error attribution; numeric effort
  rejection; unknown-name rejection; budget-field rejection when
  `supports_thinking_budget` is false; effort defaults applied from the
  resolved level; omission preserved to renderers.
- Responses: `hipengine.reasoning_controls` (`enabled`,
  `requested_effort`, `resolved_level`, `rounded`) on non-streaming responses
  and stream done events when `include_hipengine=true`; reasoning usage in
  `usage.reasoning_tokens` and
  `usage.completion_tokens_details.reasoning_tokens`.
- Capabilities: `features.reasoning_controls.model` publishes native levels,
  standard-name resolution, off support, default, numeric strengths, system
  override rule, budget support, and template family.
- Tests: `tests/test_integration_server_reasoning_controls.py` covers every
  adapter over HTTP with real renderers; Muse tests cover 1.5 levels, numeric
  aliases, conflicts, budget rejection, off rejection, metadata, and usage.
- Documentation: `docs/reference/REASONING-CONTROLS.md`, API/MODELS pointers,
  existing model-card reasoning sections, and new Muse Glimmer 1.5/1.0 and
  Qwen3.8-27B cards.

Still open (not claimed by this record): live Tier C/D probes for models other
than Muse Glimmer 1.5, the Muse 1.0 live level/off probe, Tier E quality-gate
comparisons for the default changes, and a HuggingFace-backed Tier A parity
run on hosts with `transformers` installed.
