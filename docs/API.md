---
status: current
owns: OpenAI-compatible server usage, endpoint support, request/response semantics, and current limitations.
---
# OpenAI-Compatible Server API

Last updated: 2026-12-29

hipEngine ships a thin FastAPI layer that adapts OpenAI-style requests to the
torch-free `hipengine.LLM.generate()` library API. Server dependencies are
installed by default. HTTP requests route through the in-process generation
batcher; compatible queued prompts can coalesce into one engine call, while the
remaining async lock is limited to short model/session preparation mutations.

The model plugin owns chat formatting, reasoning parsing, tool parsing and
grammar capabilities. Qwen-style XML is one protocol, not a universal prompt
format: Qwen4Exp uses its declared protocol. Query
`/v1/hipengine/capabilities` rather than inferring grammar or tool support from
a model name.

## Install

```bash
pip install hipengine
```

### Python imports

Import the public names from the package:

```python
from hipengine.server import ServerConfig, create_app, render_chat_prompt
```

`render_chat_prompt` is no longer available from `hipengine.server.api`. The
other modules under `hipengine.server` are internal and can move.

## Run

```bash
hf download shisa-ai/Qwen3.6-35B-A3B-PARO-packed
hipengine serve \
  --model shisa-ai/Qwen3.6-35B-A3B-PARO-packed \
  --served-model-name qwen-paro \
  --host 127.0.0.1 \
  --port 8000
```

`--model` accepts a local filesystem path or a Hugging Face model ID that is
already present in the local HF cache. hipEngine resolves IDs with local cache
lookups only; it does not download weights during server startup.

The module entry point is equivalent for environments that prefer `python -m`:

```bash
python -m hipengine serve --model /path/to/model --served-model-name qwen-paro
```

The server defaults to `--backend auto`, which maps exact `gfx1100`/`gfx1151`
ROCm detections to `hip_gfx1100`/`hip_gfx1151`. Unknown HIP targets warn and
select `cpu_reference` where a CPU implementation exists; nearby targets such as
`gfx1101`/`gfx1102` can force a backend with `--backend hip_gfx1100` or
`HIPENGINE_BACKEND=hip_gfx1100` after local validation.

The server also defaults to `--quant auto`. PARO model plugins select `w4_paro`;
Qwen3.5/Qwen3.6 GGUF plugins select the registered GGUF route. Supported
gfx1100/gfx1151 PARO and GGUF models need only `--model`. Backend and quant flags
remain explicit overrides.

Before a lazy model load, metadata may report the requested selectors as `auto`.
After load, model, readiness, capability, and replay payloads report the resolved
backend and quant. Auto-selected GGUF models retain the four-request AR and MTP
group caps used by the explicit `gguf_*` routes.

By default the server eagerly loads the model, loads resident weights, estimates
remaining HIP memory for KV cache plus persistent context metadata, then
preallocates `min(model max context, estimated allocatable context)`. This
automatic context selection applies to both resident routes (PARO and GGUF). Pass
`--max-context-tokens` (or `HIPENGINE_MAX_CONTEXT_TOKENS`) to force a lower cap.
When a context cannot be allocated — automatic or explicitly requested — the
resident route re-prices against current free memory and retries at a smaller
block-aligned context before giving up, logging `GGUF context request: requested
N tokens failed to allocate ... retrying at M tokens` so a substitution is never
silent. Startup fails only when the retries are exhausted. Set
`HIPENGINE_GGUF_AUTO_CONTEXT=0` for the full rollback: it turns off both the
automatic sizing and the backoff, restoring the fixed 256-token resident context
on the GGUF route and a hard failure on an unsatisfiable request. Disable eager
startup with `--no-eager-load` or `HIPENGINE_EAGER_LOAD=0`. The warmup prompt and
token count are configurable via `--eager-load-prompt` and
`--eager-load-max-tokens`. Eager startup logs `LOAD_TIMING` rows for resident
preparation, warmup generation, and total startup so weight/session load cost is
visible in ordinary server logs.

The resident KV policy is server-wide: set `--kv-storage` (`auto`, `bf16`, or
`int8_per_token_head`), `--kv-scale-dtype`, and `--kv-scale-granularity` at
startup. Requests that ask for a different KV policy are rejected instead of
rebuilding the resident model.

The defaults are `--kv-storage auto`, `--kv-scale-dtype fp32`, and
`--kv-scale-granularity per_token_head`. `auto` is BF16 for dense KV; a model
with its own KV format (Hy4's FP32 latent KV) uses that format, and refuses an
explicit `bf16` or `int8_per_token_head`. Dense GGUF automatically chooses up
to four resident request slots, reducing the count when needed to preserve a
usable context on smaller GPUs. Pass `--max-active-requests` to set the count
explicitly. Compact DMS uses one resident request; Flash-Next has its own
[shared-batch defaults](#flash-next-concurrency).
Context length, request concurrency, and KV-pool memory are independent
settings. GGUF sizing includes prefill workspaces, suspended-request
checkpoints, prefix snapshots, and MTP draft and verification state, not just
KV bytes. BF16 is the higher-precision baseline. `int8_per_token_head` opts
into the compressed policy, which stores roughly half the per-token KV bytes at
lower KV precision; on the supported dense GGUF artifact that policy selects
**176,128 tokens** of resident context on a 48 GiB W7900 at the configured KV
memory budget. That figure belongs to the int8 policy, so the BF16 default
holds proportionally less resident context at the same KV memory budget.

INT8 KV admission requires an implementation declaration covering the backend,
target architecture, weight quant, storage layout, scale dtype, and scale
granularity. Evidence additionally matches the artifact's execution fingerprint:
a measured quality rejection falls back to BF16, while an implemented contract
without a matching measurement runs as `unmeasured`, not as a qualified quality
guarantee. Artifact SHA-256 and size remain provenance. The current dense
declarations use `fp32` scales, so `--kv-scale-dtype fp16` falls back to BF16.
The reason and requested/effective storage are recorded in `/ready` and the
KVCache summary. On dense KV, passing `--kv-storage bf16` explicitly matches
the default.

Resident memory is admitted as one budget. A request's target KV and scales, its
draft KV, the verifier scratch, the decode graph, and the retained prefix
entries are priced together, and a request that does not fit is refused before
anything is allocated, naming the consumer that did not fit. That refusal is
answered as capacity rather than as an internal fault.

`/ready` also reports `model.kv_capability.max_packed_rows`, the effective
row width a packed decode batch may use. It can be below the declared
`max_direct_rows`: the direct INT8 batch leaf reads retained INT8 planes on
every full-attention layer it covers, and a long-context INT8 session keeps a
BF16 prefix of those layers for quality, so those layers have no retained
planes. One packed batch cannot run both leaves, so such a session caps the
width at one row and serializes the rows instead. The packed leaf then runs at
full declared width only when the full-attention stack is uniformly INT8.

Set `--max-active-requests` to change the maximum number of requests processed
in flight. Requests beyond that limit remain queued. The shared KV pool starts
at its configured floor, grows in page chunks up to the memory budget, and
reclaims unreferenced prefix-cache pages under pressure; concurrency no longer
reserves one full-context KV plane per request. The independent context ceiling
is `--max-context-tokens`.

Set `--kv-pool-memory-budget-mib` or
`HIPENGINE_KV_POOL_MEMORY_BUDGET_MIB` to provide an explicit KV-pool budget.
When unset, dense GGUF derives the budget from live free HIP memory after its
startup reserve.

`/ready` reports `context.effective_max_context_tokens`,
`queue.max_active_requests`, and `kv_capacity.pool` fields separately, including
the pool's current pages, high-water usage, and memory budget.

Startup logs include a compact KVCache summary
from current HIP free memory and warn when even INT8 KV is below the model's
advertised max context. The KVCache summary is emitted for both eager and lazy
startup once the resident session is prepared, and it reports the context that
was actually selected. Chat requests that omit `max_tokens` use
`--chat-default-max-tokens` (default `4096`) clamped to the remaining admitted
context. Pass `--chat-default-max-tokens auto` to restore the previous behavior
of using the full remaining context (`max_context_tokens - prompt_tokens - 1`).

Per-request deadlines are opt-in via request `timeout_ms`. Set
`--request-timeout-ms` or `HIPENGINE_REQUEST_TIMEOUT_MS` to apply a default
deadline to requests that omit the field. A request-level `timeout_ms` overrides
the server default.

GGUF MTP serving defaults to the capability-based `auto` policy: on gfx1151,
a model with a declared MTP/NextN head receives MTP when a request omits
`speculative_mtp`. Default routing uses the model plugin's executable
implementation declaration; retained evidence describes measured cells but is
not an admission gate.

On a server with no separate speculative provider, `"speculative": true` means
the same as `"speculative_mtp": true`, including its refusals, and `false` turns
MTP off. Giving the two fields opposite values, or naming a `provider`, gets a
400. So do an unknown key in either object, a `candidate_budget` that is not
a whole number, and explicit speculation with a sampling control the model's MTP
cannot apply.

The implementation declaration is the automatic scope for every artifact the
kernels implement, whether or not a measurement covers it. Admission is
capability-only: backend and architecture, KV storage, layout, scale dtype and
granularity, sampling mode, candidate depth, group width, and memory fit. A
missing measurement never withholds the path, and an artifact that routes
through the same kernels as a measured one inherits that measurement's identity
by execution fingerprint rather than by file hash. A cell whose own retained row
was measured slower than AR keeps `automatic_eligible=false` on that row, so
automatic policy does not select it.

What bounds automatic speculation is the backend's physical cell table: which
`(width, depth)` pairs the active backend package lists, capped by resident
capacity. A cell the table does not list falls back to whole-group AR rather
than running a cell nothing measured, and a width no declaration covers is a
capability miss rather than a measurement miss.

Capabilities expose the resolved plan under `certified_explicit_scope`, and
report `automatic_route_promoted`, `default_enabled`, and
`certified_default_scopes` from it. The same plan fingerprint appears in
automatic/explicit route decisions and rollback. Wrong backend, quant, KV,
capacity, group, depth, sampler, or memory fit selects K0 before backend
mutation with a stable reason. The startup summary states the resolved route and
depth rather than the configured policy. An admitted plan without automatic
eligibility is reported as `MTP explicit-only (default AR; <reason>)`, even with
the `enabled` policy. The summary marks admitted plans as `(unmeasured)` when
they lack an evidence key, evidence fingerprint, or evidence artifacts. Reason
names do not determine measurement status; sampled evidence counts too.

Qwen3.8-27B dense models and the declared Qwen3.6-35B-A3B MoE lane
route when their MTP head is available. Gemma 4 26B-A4B uses its external MTP
head on the same capability-based route. Temperature, top-p, top-k, min-p,
penalties, and seeds use the native sampled verifier; only committed outputs
advance the request's sampler counter.
The sampled route serves logprob responses, explicit token stops, and the
min-token/EOS floor, and reports the same per-token logprob the autoregressive
route reports for the request. Forced tokens and dynamic constraints retain
their ordinary-decoding fallback, and so does every one of these fields on a
greedy request, whose raw-argmax route still refuses them.
`"speculative_mtp": false` always disables MTP for a request. In the Python
API, `LLM.generate` takes the MTP route only for
`SamplingParams(speculative_mtp=True)`; the default `False` decodes without
drafts even when an assistant head is attached.

Operators may still select explicit diagnostics with
`--speculative-mtp-serving opt_in` plus `"speculative_mtp": true`. Explicit
false always forces AR. `serial_exact` remains the token-exact slow rollback
control for the legacy direct hook. Dense and MoE automatic admission follows
the implementation and evidence rules above. The capabilities manifest reports
`sampling.speculative_mtp.serving_route=true` only when this policy is enabled
and the loaded engine exposes a real MTP hook, and
`sampling.speculative_mtp.default_enabled=true` when the default policy routes
compatible requests through MTP. Independent MTP requests are submitted
separately to the resident scheduler, which can batch their proposal and target
work within supported physical width/depth cells; a positive
`--generation-batch-window-ms` is not required. HTTP queue-group width is not
proof of physical verifier concurrency. Capabilities report the Generation-2
frontier ceiling separately
from the admitted plan's `resident_capacity` and `realized_group_rows`.
Dense uniform INT8 KV MTP supports both single-request and packed multi-request
verification when the admitted storage layout supplies retained INT8 payload
and scale planes for every required attention layer. The effective physical
width is bounded by the resolved capability; a wider resident capacity does not
by itself prove a wider verifier. Compact-DMS serving supports singleton native
NextN verification with transactional rollback; it does not support packed DMS
ownership. See
[INT8 MTP serving](reference/INT8-MTP-SERVER-READINESS.md) and
[DMS serving](reference/DMS-SERVING.md) for their separate contracts. The
complete per-model/per-backend policy matrix — what is automatic, what is
explicit-only, and the per-request force semantics — is
[MTP-SERVING.md](MTP-SERVING.md).
Explicit requests for missing implementation capabilities return HTTP 501 with
the reason; automatic requests can use AR. MTP context is bounded by the
target's allocated capacity, with no fixed 1,023-token admission cap.
Capabilities also expose the
restart-scoped circuit breaker. Three consecutive backend/runtime failures open
one model/backend/profile/context scope, where the context bucket is the
realized prompt length rounded up to 256 tokens. A completed request in the
same scope clears the count if it drafted tokens and had no recovered MTP
failure. Retryable admission rejections, client validation errors,
cancellations and deadline errors do not count. An open scope stays open.
`POST /v1/hipengine/speculative_mtp/rollback` disables MTP for all new requests without
racing in-flight cycles, and restart resets the state. An explicit MTP request
then fails with `speculation_unavailable` and the reason `mtp_circuit_breaker_open`
or `mtp_operator_rollback` (HTTP 503, or an error event after SSE has started).
Automatic selection may use AR and reports the substitution through
`generation_shape.route="default"`, `generation_shape.route_decision.reason`
with the breaker snapshot, and `speculative_mtp.effective_route="default"` plus
the matching `speculative_mtp.decision_reason`.

**DMS sidecars.** Pass `--dms-metadata-path /path/to/dms_metadata.json`
when starting the server, or `dms_metadata_path="/path/to/dms_metadata.json"`
to `hipengine.LLM`. The metadata selects the retention policy; `--kv-storage`
(or the library's `kv_storage`) selects `bf16` or `int8_per_token_head` compact
payloads. Compact INT8 uses FP32 per-token/head scales. Dense INT8 policy
records do not select the compact codec.

With an exact-budget sidecar, the compact store is sized for the rows the
policy keeps at the served context, not for every token. A request's
`max_tokens` is clamped to the store left after its retained prompt; a clamped
reply ends with `finish_reason: "length"`. The startup banner prints the output
limit after a short prompt and after a long one. Threshold-mode sidecars keep
full-retention sizing and no clamp.

DMS defaults to one resident request; wider residency fails because packed
ownership is not implemented. The default `radix` cache supports complete-prompt
hits, extensions, and branches that share a stored position, for both compact
codecs and NextN MTP. Complete hits restore compact KV, INT8 scales,
token positions, eviction flags, and Conv/GDN state into a fresh private session;
they do not reuse generated output. Set `--prefix-cache off` to disable caching.

Extensions and branches restore cold pre-compaction BF16 KV and recurrent state,
compute only the uncached suffix, then reselect retention over the combined
prompt. The cache retains raw predictor scores so exact-budget selection uses
the new prompt length rather than the previous prompt's eviction mask. These
host copies preserve dense prompt-attention semantics without keeping a dense
device decode shadow. They consume more host memory than compact snapshots alone.

Stored prompts have a host budget of 4 GiB, or
`HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES`. A prompt is stored at its end, and
at some of the positions where the prefill's chunks end anyway: the first one,
the last one before the end, the quarters of a prompt of 1,024 tokens or more,
and where it parts from an earlier prompt. If all of that does not fit, the last
position that does is stored. Prompts that begin alike share the rows of that
beginning. When the budget is full, earlier turns of a conversation go first,
then the least recently used. Lookup chooses the longest compatible beginning;
without one there is a cache miss, not a feature refusal. An extension resumes the cached computation rather
than recomputing its prefix at the longer prompt's chunk widths. Width-dependent
arithmetic can therefore produce different tokens from a fresh whole-prompt
prefill; exact cache hits do not have this partition difference.

A stored prompt can also hold the NextN drafter's K/V and hidden row. If the
copy covers less of the prompt than the target reuses, or is missing, cached
target hidden rows prime NextN from there without replaying target prefill.
MTP continues through the serial transactional verifier rather than dense target
graphs. Completed requests release their private sessions; owned cache entries
survive until eviction, reconfiguration, or engine close.

Prefix telemetry reports `reuse_scope="prompt_prefix"`, reused and executed
prefill tokens, and `cache_host_bytes`, which includes the drafter's copies.
`cache_resident_bytes` is separate from live target KV.
MTP timing fields `specdec2_mtp2_prompt_prime_rows` and
`specdec2_mtp2_prompt_reused_rows` distinguish draft work from restored state.

After a session has been prepared, `GET /ready` reports `dms.status: "prepared"`
and `dms.policy` describes the selected compact route, loaded sidecar path,
window, target compression, prefill/decision modes, storage and resolved scales.
`"requested"` means DMS was selected but no prepared policy is available;
`"disabled"` means it was not selected and no prepared policy is available.
For compact INT8, the resolved scales are FP32 per token/head even if the server
request used the default FP16 scale setting.

`dms.active_stores` reports formats read from currently owned backend stores;
it is empty when none exist. `dms.last_observed_store` preserves format metadata
from the most recently released store, or is null before one has been observed.
It is not a live allocation or a capacity measurement. Each observed format
includes `device_payloads` to distinguish device-backed storage from a host-only
backend. `kv_capacity` retains the server's requested storage/scale settings and
labels them with `configuration_source: "server_request"`.
`model.kv_capability` is capability provenance, not a live storage inventory;
compact DMS uses `scope: "compact_dms_configuration"`, separate from dense
approximate-KV evidence. Non-streaming choice telemetry exposes
`hipengine.diagnostics.dms`, including actual compression, live rows, device
bytes and eviction counters.
Target compression is a policy setting, not a promise of achieved compression:
the protected recent window and generated tokens affect the retained size.
A local W256/2× sidecar is a different policy from a published W8192 sidecar;
use the loaded metadata rather than the sidecar's name to identify it.

**MTP + thinking (reasoning effort).** The Qwen raw-argmax MTP proposer/verifier is
exact only for the greedy fast path, so host-sampler thinking-budget enforcement
(soft-close bias, EOS suppression, hard-close forcing) would make it inexact.
A numeric limit named in the request is always enforced: `hard_think_cap`,
`max_think_tokens`, `thinking_token_budget`, `budget_tokens` or `max_tokens`
inside `reasoning`/`thinking`, or a positive `min_answer_tokens`. Automatic
speculation serves it on MTP where the model can and with ordinary decoding
elsewhere. A request that also asks for `speculative_mtp` gets a 400 naming
`thinking_budget` when the model cannot do both. A model that cannot encode the
closing marker refuses the limit by name as well. Only that request can waive its
limit, with `"speculative_mtp": {"enabled": true, "thinking": "hint"}`.

Every other budget is a default that follows from the reasoning level, and
`--speculative-mtp-thinking` (env `HIPENGINE_SPECULATIVE_MTP_THINKING`) chooses
what an MTP request does with it:

- **auto** (default): **hard** where the loaded MTP provider verifies a thinking
  budget itself (it declares processed target verification with
  `thinking_budget`: the Qwen4 / Qwen3.8 Flash-Next head), **hint** elsewhere.
  Such a provider serves the budgeted request on MTP: measured on Flash-Next
  and Qwen4 (gfx1151), outputs below the cap are token-identical to the relaxed
  form with no consistent throughput change, and a request that reaches its cap
  closes reasoning and answers instead of reasoning through `max_tokens`. On
  Qwen3.8-27B the budget is served by host processing at a 16-36% wall-time
  cost, so auto keeps hint there.
- **hint**: keep the reasoning hints in the rendered prompt and relax
  host-sampler enforcement so the request stays raw-greedy-compatible.
  Reasoning can then run until `max_tokens`.
- **hard**: keep full host-sampler enforcement. A provider that verifies the
  budget serves it on MTP; elsewhere automatic selection uses AR and explicit
  MTP returns a named capability error.

For MTP requests, `thinking_policy` names the resolved policy. In buffered
responses and terminal stream metadata, `thinking_controls` reports what
happened to the sampler budget at dispatch:

- `not_applicable`: no active budget entered dispatch.
- `prompt_hint_only`: dispatch removed the active budget.
- `hard_controls_preserved`: the budget remained active, even under `hint`.
  This does not mean the cap fired. Check `finish_details.forced_close` for that.

Clients that previously accepted only two values must also accept `not_applicable`.

A request with JSON-object close forcing or a required tool call keeps its budget
under every policy: the budget's phase tracker is what keeps the forced output
out of an open reasoning block. The complete typed plan and target capacity still apply;
prompt length alone is not an MTP qualification gate.
A request that actually samples is served by the sampled MTP route, which
applies the budget per verified row: the phase machine, EOS suppression, and
soft-close bias run on each row's own state, and a reached hard cap queues its
close sequence from inside the cycle that reaches it. A request can override
the server policy with
`"speculative_mtp": {"enabled": true, "thinking": "auto" | "hint" | "hard"}`;
an explicit `hint` or `hard` is honored as given. The capabilities manifest
reports the configured policy as `sampling.speculative_mtp.thinking_policy` and
what it resolves to for the loaded model as
`sampling.speculative_mtp.thinking_policy_resolved`; each MTP response reports
the resolved `thinking_policy`.

Gemma 4 MTP applies the autoregressive controls to each verified target row,
including thinking budgets, forced closing sequences, `min_tokens`, logprobs,
and token-stop sequences. Those controls do not require an AR substitution.
Rejected speculative rows do not advance the committed control state.
Gemma's resident MTP route physically packs up to four requests into target
verification and assistant projection calls. Requests keep independent KV,
sampler state, and unpublished output; cancellation releases only that request.
Prompt prefill and attention execute against each request's own cache. Packed
verification uses the row-exact target implementation, including under the
production profile. `GenerationOutput.telemetry.diagnostics` reports
`physical_target_request_widths` and `physical_proposal_request_widths`.
Gemma defaults to fair prefill/decode scheduling so arriving requests can join
active generation; an explicit `HIPENGINE_PREFILL_DECODE_POLICY` overrides it.
Physical widths can be smaller than the live request count when requests reach
their next speculative cycle at different times. When a request needs another
cycle, peers may compute ahead with at most two cycles of unpublished output;
cancellation discards that private output.

Qwen3.8 Flash-Next ships its MTP head as a separate GGUF. `hipengine serve
--model <shard directory>` finds it beside the target (the shard directory and
its `MTP/` subdirectory, the parent and its `MTP/`, then neighbouring
directories whose names contain `mtp`), loads only a file that passes the MTP
head's GGUF contract, and needs no `--speculative-provider` or `--draft-model`.
`--draft-model <head.gguf>` alone pins a specific head. Under the default
`--speculative-mtp-serving auto`, greedy and processed-argmax requests draft
without asking; a sampled request drafts when it sends `speculative_mtp: true`.
Several requests draft side by side (see "Flash-Next concurrency").

Generic draft-model providers are a separate route. Some draft by default (Muse
Glimmer's DFlash, Qwen3.8-27B's DFlash2); Laguna's is explicit-only. Laguna's
DFlash drafter uses it on gfx1151, for one request at a time:

```bash
hipengine serve \
  --model /path/to/Laguna-S-2.1-Q4_K_M.gguf \
  --backend hip_gfx1151 \
  --quant gguf_q4_k_m \
  --speculative-provider dflash \
  --draft-model /path/to/Laguna-S-2.1-DFlash \
  --speculative-candidate-budget 4
```

Ordinary completion/chat requests still use target-only AR. Select the retained
provider per request with `"speculative": true`, or with the explicit object
`{"enabled":true,"provider":"dflash","candidate_budget":4}`. Blocking and
streaming requests both work. The Laguna adapter admits only raw
greedy target top-1 with BF16 KV; sampled/processed logits, logprobs, thinking
budget controls, forced/suppressed tool controls, structured processors, custom
EOS policy, non-BF16 KV, another provider, or another budget fail closed before
resident target/drafter allocation. Token/string stops remain supported. The capabilities manifest
reports this under `sampling.speculative`. Drafting is slower than plain
decoding on this model, so it runs only when a request asks for it.

### Several models

`hipengine serve` is a small router process in front of one worker process per
model. Add models while it runs; all of them share its port:

```bash
hipengine serve --model /models/A                # terminal 1
hipengine add /models/B --served-model-name b    # loads on a free GPU
hipengine ps                                     # models, GPUs, memory, requests
hipengine unload b                               # free the GPU; a request reloads it
hipengine remove b                               # unload and stop listing it
```

Clients choose a model with the usual `model` field. With one listed model the
field is optional. With several, a request without it gets HTTP 400.

One GPU holds one model, and each model runs on one GPU:

- `--gpu N` chooses the GPU, numbered as `HIP_VISIBLE_DEVICES` numbers it. The
  default is a free one. A `HIP_VISIBLE_DEVICES` set for `serve` limits the
  router to those GPUs.
- `add` fails if no GPU is free, unless `--replace` (with `--gpu` when there are
  several) unloads the model that holds it. If the new model then cannot load,
  the old one is loaded again and the new one is not listed.
- `add` takes every model option of `serve`, such as `--max-context-tokens`, and
  the `HIPENGINE_*` variables and directory of the shell that runs it.
- With `--no-eager-load`, `serve` and `add` only list the model. The first
  request loads it.

A POST request to an unloaded model loads it and waits. If no GPU is free, it
takes the GPU of the idle model that was unused for longest. It never interrupts
a request and never unloads a pinned model (`--pin`, `hipengine pin`); if that
leaves no GPU, it gets HTTP 429 `engine_busy` with `Retry-After`. A GET request
never loads a model: it gets HTTP 503 `model_not_loaded`.

`unload` and `remove` wait for running requests; `--force` cancels them. An
unloaded model loses its prefix cache, chat sessions and continuation handles.
`serve --idle-unload-seconds S` unloads unpinned models that had no request for
that long.

If a worker stops unexpectedly, its open streams end with a `routing_failed`
error event, other models go on, and the next request loads the model again.

What `add` and `remove` change lasts until the router stops. For a fixed set, use
a file:

```toml
# hipengine serve --config models.toml
[[models]]
model = "/models/A"
gpu = 0
pin = true

[[models]]
model = "/models/B"      # relative paths start at this file's directory
name = "b"
load = false             # load on the first request
max-context-tokens = 65536   # any other `serve` model option
```

These endpoints answer for all models: `/health`, `/v1/models` (`loaded`, `state`
per model), `/v1/jouzu/model-catalog`, and `/ready`, which returns 503 when a
model failed. `/ready` and `/v1/hipengine/capabilities` describe one model when
`?model=NAME` is given or only one is listed. Other GET endpoints need
`?model=NAME` when several are listed.

`add` and the other commands use a Unix socket that only your user can open
(under `$XDG_RUNTIME_DIR/hipengine`). They are not available over HTTP or with
the API key. With several routers running, choose one with `--port`.

`hipengine worker` takes the options of `serve` for one model and serves it
without the router. Use it to measure or debug the engine alone.

### Context length

The longest context is the length the model was published with. hipEngine has no
shorter limit of its own, except in the cases below. Memory can still be too
small: the server then reports an out-of-memory error.

Set the length with `--max-context-tokens`, or `max_sequence_length` in Python.
Without it, Qwen GGUF models take the longest context that fits, as described
above. [NemoChonk Flash](model-cards/MODEL-NEMOCHONK-FLASH.md#what-stays-in-memory)
sizes the shared cache and request slots together, including rollback state
and any draft or vision weights. Other models take their published length if
its history fits in half the memory left after the weights and 4 GiB, and a
shorter one if not. Each model also has a minimum, from 4,096 to 32,768 tokens.

**Qwen4-35B-A3B with 262,144 tokens on a 24 GB card.** Use the `UD-IQ3_XXS`
quantization; `UD-Q4_K_XL` leaves almost no room for context.

```bash
hipengine serve --model /models/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS --max-context-tokens 262144
```

The server then takes one request at a time and stores its history as INT8. There
is room for a drafter: add
`--draft-model /models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`, and
send `"speculative": true` with the requests that should use it.

Muse Glimmer accepts a length beyond the one it was trained for, with a warning.
No option adds YaRN or other position scaling to a model yet. Laguna uses the
YaRN scaling that its own file describes.

These paths still have a shorter limit:

- Dense Llama in the `strict` profile, or with an attention head width other
  than 32, 64, 96, 128, 160, 192 or 256: about 15,800 prompt tokens.
- Gemma 4 with BF16 history and head widths other than 256 and 512.

### Muse Glimmer 1.5

Use the 1.5 target GGUF for text on `hip_gfx1151` or `hip_gfx1100`. For
images, pass the matching 1.5 projector with `--vision-model`. Do not mix
versions: the tokenizer, patch layout and image positions changed. For
faster text, put the 1.5 DFlash2 file (`dflash-*.gguf`) beside the model: the
server finds it and drafts by default. The `dflash` provider below reads the
draft architecture from the file.

You do not need to align image dimensions yourself. Muse Glimmer preprocessing
uses Lanczos resizing to fit each image to the 28-pixel merged patch grid and
4,096-image-token limit before normalization. It skips resizing for aligned
images within that limit. [Images in a conversation](#images-in-a-conversation)
lists the formats and limits of the server.

For text only, you can also load the original `Muse-Glimmer-1.5-30B-INT4`
checkpoint directory without converting it to GGUF. To use DFlash2, pass the
matching `Muse-Glimmer-1.5-30B-INT4-assistant` directory as `draft_model`
and set `speculative_provider="dflash"` on `hipengine.LLM`. Use BF16 KV.
The packed path does not accept a vision projector.

A SoloSpec adapter drafts without a second model. Pass its GGUF as `--draft-model`
with `--execution-profile fast`. See the
[model card](model-cards/MODEL-MUSE-GLIMMER-1.5.md#solospec-drafting-without-a-draft-model).

Muse Glimmer 30B ships a block-diffusion drafter (DFlash) as a separate
`dflash-*.gguf` sidecar beside the target artifact. DFlash drafts candidate
tokens and verifies them against the target, so its greedy output is identical
to autoregressive decoding (`exactness_mode: target_corrected_greedy`). The
server uses it for every request it can serve and decodes the others
autoregressively. A single `dflash-*.gguf` in the model's folder is found
without options. To use a drafter from somewhere else, name it:

```bash
hipengine serve \
  --model /path/to/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --served-model-name muse-glimmer \
  --speculative-provider dflash \
  --draft-model /path/to/dflash-Muse-Glimmer-30B-Q4_K_M.gguf
```

`"speculative": false` turns it off for a request, and
`--speculative-mtp-serving off` keeps the server from looking for a drafter.
`"speculative": true`, or the object
`{"enabled": true, "provider": "dflash", "candidate_budget": 4}`, requires it: a
request that DFlash cannot serve is then refused, not decoded without it.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer",
    "messages": [{"role": "user", "content": "Write a haiku about GPU kernels."}],
    "temperature": 0,
    "max_tokens": 64,
    "speculative": true
  }'
```

The provider serves one prompt without images, `n=1`, raw greedy target top-1
(`temperature=0`), and BF16 KV. It does not serve sampled logits, logprobs,
grammar-constrained decoding, multi-token stop sequences, forced-token queues, or
non-BF16 KV; single-token stops remain supported.
`--speculative-candidate-budget` sets the draft depth (default 4). Streaming
(`"stream": true`) is supported and returns the same tokens as the buffered
response. The response reports the route under
`hipengine.generation_shape.route`: `speculative` for DFlash, `default` for AR.

`--speculative-mtp-serving` is the native-MTP policy for models that ship an MTP
head (for example Qwen3.8 Flash-Next). For Muse Glimmer only `off` matters.

The same provider is available from the library API:

```python
from hipengine import LLM, SamplingParams

llm = LLM(
    model="/path/to/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
    speculative_provider="dflash",
    draft_model="/path/to/dflash-Muse-Glimmer-30B-Q4_K_M.gguf",
    kv_storage="bf16",
)
out = llm.generate_speculative_detailed(
    ["Write a haiku about GPU kernels."],
    SamplingParams(temperature=0, max_tokens=64),
)
print(out[0].text)
```

Set `HIPENGINE_API_KEY` or pass `--api-key` to require OpenAI-style bearer
authentication:

```bash
export HIPENGINE_API_KEY=local-secret
curl -H 'Authorization: Bearer local-secret' http://127.0.0.1:8000/v1/models
```

### Checkpoint-specific options

| Target | What to pass | Request limits |
| --- | --- | --- |
| [Qwen4-35B-A3B](model-cards/MODEL-QWEN4-35B-A3B.md) | Directory with both target shards; optional Q8 MTP head or DFlash2 GGUF (`qwen4_exp_dflash2`) | Use the target's own chat template. For [images](#images-and-videos-with-qwen4-35b-and-flash-next), its own `mmproj` with `--vision-model`. |
| [Qwen3.8-27B](model-cards/MODEL-QWEN3.8-27B.md#dflash2-speculative-decoding) | `Q4_K_M` GGUF; optional DFlash2 drafter directory with `--speculative-provider dflash2 --draft-model` on `gfx1151` and `gfx1100` | The drafter serves up to four active requests at a time; wider batches use the ordinary batch. |
| [Gemma 4 images](reference/GEMMA4-VISION.md) | Matching `mmproj` via `--vision-model` or `vision_model` | [Images in any message](#images-in-a-conversation), not audio. |
| [Inkling 2 Mini](model-cards/MODEL-INKLING2-MINI.md) | Packed GGUF, optional matching `dspark` draft GGUF | Ordinary text can stream. Use non-streaming requests for DSpark. |
| Dense Llama | Local directory containing `config.json`, tokenizer and safetensors | [Dense decoder requirements](MODELS.md#dense-llama-checkpoints) apply. |

See [draft providers](MTP-SERVING.md#separate-draft-providers) for the
model-specific names. Loading a vision projector does not enable drafting.

### NemoChonk on Strix Halo

Use the original safetensors directory, including the tokenizer and model
configuration. No GGUF conversion or separate vision projector is needed.

```bash
hipengine serve --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --backend hip_gfx1151 --served-model-name nemochonk \
  --max-context-tokens 8192 --max-active-requests 1
```

For text chat, use `/v1/chat/completions`. The server separates reasoning
from answer text and parses Mistral v15 tool calls. Streamed replies send
reasoning, text and tool-call arguments as they are generated; with `logprobs`
they are sent when complete. For streamed tools,
wait for the completed call before executing it. Text can come before the
calls, not after them: a call is followed by another call or the end of the
reply. Send tool results back with the matching `tool_call_id`.

- **Images:** any message can hold them; see
  [Images in a conversation](#images-in-a-conversation). The first image loads
  Pixtral.
- **Drafting:** on `gfx1151`, a greedy request uses the built-in draft head while
  at most three requests run. Set `"speculative_mtp": true` to use it for other
  requests, or `false` to turn it off. Leave it out for grammar constraints
  (tools, JSON), JSON close forcing and logprobs: those use ordinary decoding.
- **Capacity:** the default context is the model's 1,048,576 tokens or
  [what memory holds](#context-length). Up to eight requests can share the
  resident model and its KV pool. The
  [model card](model-cards/MODEL-NEMOCHONK.md#open-limits) distinguishes
  long-context retrieval tests from short generation checks.

The ternary GGUF of [NemoChonk Flash 422B](model-cards/MODEL-NEMOCHONK-FLASH.md)
is served the same way, from the directory that holds its shards. Separate
files [add drafting and images](model-cards/MODEL-NEMOCHONK-FLASH.md#drafting-and-images).

### Hy4 Flash text inference

The `hy_v4_flash` GGUF plugin runs text generation on `gfx1151` with the
Q4_K routed experts resident in GPU-accessible memory. It reads Engram rows
on demand from the original GGUF on SSD. Keep all shards together and pass
the first shard or a directory containing just that model.

```python
from hipengine import LLM, SamplingParams

llm = LLM(
    "/models/gguf/nace-ai-Hy4-flash-Q4_K_M",
    backend="hip_gfx1151",
    max_sequence_length=4096,
)
try:
    print(llm.generate("The capital of Japan is", SamplingParams(temperature=0, max_tokens=16))[0])
finally:
    llm.close()
```

This route processes one prompt at a time. Production uses matrix instructions
for prompt attention, with FP16 inputs and FP32 accumulation. `strict` uses
FP32 products. Both store the latent cache in FP32. Engram offload does not
offload the expert weights. Greedy output is not necessarily identical to
llama.cpp: the two runtimes use different projection arithmetic. The
GGUF route does not include speculative drafting or vision.

[Hy4.1 Flash INT4](model-cards/MODEL-HY4.1-FLASH.md) runs from its published
safetensors directory instead, with its drafter and image input.

`hipengine serve` supports [tool calling](#tool-calling), JSON schema, regex
and choice output on Hy4, with reasoning on or off. All of them are enforced
while decoding by an output grammar.

## Endpoints

| Endpoint | Status | Notes |
| --- | --- | --- |
| `GET /health` | Built in | Unauthenticated liveness probe; does not imply model readiness. |
| `POST /v1/hipengine/eval` | Built in | Scores reference tokens on the live engine. Send a nonempty `items` array with an `id`, `prompt_ids` and `gold_ids` for each item. Both token lists must be nonempty. `top_logprobs` accepts 1–20 (default 1). Evaluation shares capacity with generation requests. |
| `GET /ready` | Built in | Unauthenticated readiness/capacity probe. Returns HTTP 200 when ready and HTTP 503 while startup is not ready or the engine service cannot accept work; loaded-model metadata includes artifact-scoped approximate-KV capability provenance. |
| `GET /v1/models` | Built in | Returns the single served model id plus `hipengine` status metadata: backend/quant, loaded state, compact capability summary, context defaults, KV policy/estimate and artifact-scoped capability decision, routing count, and capabilities URL. |
| `GET /v1/hipengine/capabilities` | Built in | Authenticated hipEngine manifest for served model/config, immutable approximate-KV capability identity/decision, context defaults, tokenizer availability, streaming/logprobs/tool/reasoning support, sampling execution/native/MTP/generic speculative-provider status, request-timeout support, cache/session status, routing count, tensor-parallel topology/status, and unsupported fields. |
| `POST /v1/hipengine/speculative_mtp/rollback` | Built in | Authenticated runtime rollback: automatic requests use AR and explicit MTP requests fail until server restart, while in-flight owned cycles retire through the RF3 lifecycle contract. Returns direct circuit-breaker state. |
| `GET /v1/hipengine/decode` | Built in | Authenticated read-only decode-path telemetry: the active execution path and, when the engine batches decode, the physical batch state (state slots, max positions, live slots, steps, step-width histogram, imports, releases, failure). Reports `available: false` with a fixed `reason` when the engine has no hook or the hook fails. |
| `GET /v1/hipengine/sessions` | Built in | Authenticated metadata-only listing for app-local chat transcript sessions plus continuation-handle counts. Does not include prompt, generated, or tool-result text. |
| `DELETE /v1/hipengine/sessions/{session_id}` | Built in | Authenticated deletion of one app-local chat transcript session. Returns whether a session was removed. |
| `POST /v1/hipengine/sessions/{session_id}/fork` | Built in | Authenticated app-local transcript fork into a new session id. Clones visible transcript messages only; no resident KV state is reused. |
| `POST /v1/hipengine/sessions/{session_id}/rollback` | Built in | Authenticated app-local transcript rollback to a requested `message_count`. Trims visible transcript messages only; no resident KV state is reused. |
| `GET /v1/hipengine/sessions/{session_id}/snapshot` | Built in | Authenticated export of a versioned app-local transcript snapshot, including visible messages and compatibility metadata but no resident KV state. |
| `POST /v1/hipengine/sessions/{session_id}/snapshot` | Built in | Authenticated restore of a compatible transcript snapshot into the path session id after model, tokenizer, role, content, and tool-transcript validation. |
| `GET /metrics` | Opt in | Unauthenticated Prometheus metrics when the server starts with `--metrics prometheus` or `HIPENGINE_METRICS=prometheus`. Includes request/token counters, generation-queue and resident-loop state, KV pool, graph buckets, and speculative MTP serving/acceptance metrics. |
| `POST /v1/hipengine/tokenize` | Built in | Tokenizes raw text with the served tokenizer when available. |
| `POST /v1/hipengine/detokenize` | Built in | Decodes token ids with the served tokenizer when available. |
| `POST /v1/hipengine/count_tokens` | Built in | Counts raw text or rendered chat messages after applying the server chat template, tool markup, thinking controls, and optional app-local `session.id` transcript prefix. Chat diagnostics include lowered thinking-budget close-token metadata when tokenizer support is available. |
| `POST /v1/hipengine/fit_context` | Built in | Reports prompt tokens, effective max tokens, max allowed/recommended `max_tokens`, required/overflow context, and clear/truncation policy using the same admission arithmetic as generation, including optional app-local `session.id` transcript prefixes plus `session.context_overflow_policy` for chat. Chat diagnostics include the same thinking-budget close-token metadata as `count_tokens`. |
| `POST /v1/audio/songs` | Built in for a song model | Lyrics plus a style prompt to one song, on the model's own pipeline (`LLM.generate_song()`). Returns `audio/wav` (48 kHz stereo PCM), or a JSON provenance document with `response_format: "json"`. One request runs at a time; a second concurrent request is refused with a retryable 429. Only a model whose plugin declares the `song` surface serves it; a text model answers 501. |
| `POST /v1/completions` | Built in | Text prompt(s), one token-ID row, or token-ID rows to `LLM.generate()`. Exact-token prompts support live SSE for one row and buffered SSE for multiple rows; they do not support `echo`, continuations, or sessions. For a single prompt with `n=1` and `echo=false`, `stream=true` uses token/chunk SSE from `LLM.stream()` when available; multi-prompt, `n>1`, and echo streaming fall back to buffered SSE. |
| `POST /v1/chat/completions` | Built in | Renders text messages with roles `system`, `developer`, `user`, `assistant`, or `tool` to a Qwen-style prompt and calls `LLM.generate()` / `LLM.stream()`. Hy4.1 Flash, Muse Glimmer, NemoChonk, Gemma 4, Qwen4-35B and Flash-Next also read [images in any message](#images-in-a-conversation), with streaming and tools. Text supports token-level `stream=true` SSE for `n=1`; `n>1` streaming returns buffered per-choice chunks. `<think>` spans are separated into `reasoning_content` (non-streaming) or `delta.reasoning_content` chunks (streaming). Accepts OpenAI `tools` / `tool_choice` and returns `tool_calls` from Qwen-style XML function envelopes or legacy `<tool_call>{...}</tool_call>` output. |

### Decode telemetry

`GET /v1/hipengine/decode` is authenticated like the other `/v1/hipengine/*`
endpoints and is read-only. It exists to separate *logical* concurrency from
*physical* batch width: HTTP requests in flight say nothing about how many rows
the decode step actually advanced, while `decode.ar_batch.step_widths` is the
owner's own histogram keyed by physical row count (`"1"`, `"2"`, ...).

```json
{
  "object": "hipengine.decode_telemetry",
  "available": true,
  "decode": {
    "decode_path": "qwen4exp_full_model_ar_batch",
    "ar_batch": {
      "state_slots": 2,
      "max_positions": 2048,
      "live_slots": 2,
      "steps": 63,
      "step_widths": {"2": 63},
      "imports": 2,
      "releases": 0,
      "failure": null
    }
  }
}
```

The payload is a snapshot, not a transaction against device state: a step that
completes between the snapshot and the response makes `steps` and `live_slots`
lag by one step. `live_slots` counts pinned physical slots, so it can differ
from the number of requests that have finished generating while their slot is
still being released. When no decode hook exists, the response is
`available: false` with `reason: engine_has_no_decode_telemetry`; when the hook
raises, it is `available: false` with `reason: decode_telemetry_unavailable`
and the exception detail is logged server-side rather than returned; when the
hook returns a non-object payload, it is `available: false` with
`reason: decode_telemetry_malformed`.

`GET /v1/hipengine/capabilities` publishes the same probe under a top-level
`decode` key, so a client can discover the route before sending a request. It
reports `available`, `path`, and, for an engine whose telemetry carries the
batch key, an `ar_batch` envelope: `enabled`, `rollback_env`, `max_rows`,
`request_capacity`, `staging_runners`, `mtp_rows_join_batch`, `active`, and
`scope`. Both surfaces call one probe, so they cannot disagree about the active
path. `active` is the live snapshot (including the block pool's `pool_blocks`
and `free_blocks`) and is `null` before the runner selects a path. A provider
whose telemetry does not carry the batch key reports `ar_batch: null` instead of
inheriting this envelope.

#### Per-request decode width

`generation_shape` describes the queue: each HTTP request that arrived on its
own is its own queue group, so `queue_group.request_count` and
`verifier_rows` describe planning, not the physical decode width. A completed
response therefore also reports the width its own decode steps ran at, under
`choices[].hipengine.diagnostics.decode_batch`:

```json
{
  "execution_path": "qwen4exp_full_model_ar_batch",
  "steps": 2,
  "step_widths": {"4": 2},
  "max_width": 4,
  "state_slots": 4
}
```

`step_widths` is this request's own histogram, so a request that shared every
step with three peers reports `{"4": n}` while a request that ran alone reports
`{"1": n}`. The field is absent for a request that never held a batch slot and
for an MTP row, which reports its own provider telemetry instead. The server-wide
histogram stays at `/v1/hipengine/decode`.

#### Flash-Next concurrency

Flash-Next serves concurrent requests through one shared decode batch. Each
request is prefilled on one of two c1 staging runners, its state moves into a
batch slot, and the staging runner is free for the next arrival. Every decode
tick then advances all batched requests in one step. The slots share one paged
KV block pool sized from the device memory left after startup, and a request
holds the blocks its prompt plus `max_tokens` need, so a short request costs a
few blocks rather than a full-context window.

- `--max-active-requests` sets the request count (default 8, at most 64, the
  row bound of the batch decode kernels). A request waits in the queue while no
  slot or not enough pool blocks are free.
- A request longer than a batch slot (65,536 positions) or than the whole pool
  decodes on its staging runner instead of in the batch.
- Requests that draft stay in the shared batch. One pass checks the drafts of all
  of them, up to 64 rows, and advances the others by one token. Before each pass
  the scheduler leaves out the drafters that would slow down the requests as a
  whole ([how](reference/DRAFTING.md#several-requests-at-once)). With
  `--max-active-requests 1` a request drafts on its staging runner.
- `HIPENGINE_QWEN4_EXP_AR_BATCH=0` restores one c1 runner per request (two
  requests by default).

Flash-Next declares the `token_budget` prefill/decode policy: each scheduling
round runs one prefill segment and one decode step for every decoding request.
The segment goes to the shortest rest of a prompt. A prompt that has begun only
gives way to one of less than half its rest, and every fourth segment belongs to
the request that waits the longest. Idle prefill keeps the runner's
large-chunk budget, also while decode is due. Then it returns at a completed-layer
boundary after about 150 ms of prefill work, or at the end of the chunk if that
comes within about 400 ms. Unfinished chunks keep their state
and resume on a later round. A layer cannot be interrupted, so this is time
sharing, not a hard inter-token latency guarantee.
`HIPENGINE_DECODE_PREFILL_TOKEN_BUDGET` changes the active-decode token bound.
An explicit `HIPENGINE_ROUND_PREFILL_TOKEN_BUDGET` controls both active and idle
rounds unless the active-decode bound is also explicitly set.
`HIPENGINE_PREFILL_DECODE_POLICY`, `HIPENGINE_ROUND_PREFILL_TOKEN_BUDGET`, and
`HIPENGINE_ROUND_DECODE_ROW_BUDGET` override the declaration.

#### Flash-Next prefix reuse

With the default `--prefix-cache radix`, Flash-Next keeps device checkpoints of
prompt state and prefills only the part of a new prompt that no checkpoint
covers. A checkpoint holds the attention K/V and index rows, the recurrent
GDN, convolution and PLE state, and, for MTP requests, the draft's state. Each
request checkpoints its first prefill boundary behind 256 tokens, its prompt
end, the last prefill chunk before it, three evenly spaced points on prompts of
8,192 tokens or more, and the point where it branches from cached history.
Prompts that begin alike share their K/V rows rather than copying them.

A request reuses the deepest checkpoint that its prompt continues. The same
prompt again needs no prefill while its answer is kept (32 MiB of logits in
all). An MTP request needs a checkpoint with draft state; if an ordinary request
stored the prompt, the first MTP request adds that state. Prompts of 256 tokens
or fewer are not cached. A miss is reported, never refused. On gfx1151 with a 24,827-token prompt, a follow-up turn took 0.61 s to
first token instead of 21.1 s without the cache, with identical greedy output.

Checkpoints use device memory up to
`HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES` (default: a quarter of the free
device memory at the first request, or one full context if that fits in half of
it, and at most 32 GiB). When that budget is full, a checkpoint moves to
page-locked host memory instead of being discarded: earlier turns of a
conversation first, then the least recently used. The host keeps up to
`HIPENGINE_PREFIX_HOST_PARK_BYTES` (default: at most 8 GiB and one quarter of
host `MemAvailable` when the model is loaded; `0` disables this) and drops
checkpoints in the same order. A returning prompt copies them from there before
prefilling only its new suffix. Nothing is prefetched before the next turn. `usage.prompt_tokens_details.cached_tokens` and the `prefix_cache`
diagnostics report each request's reuse; a host restore reports
`source="host_parked"`, and `/v1/hipengine/decode` reports resident, parked and
host-byte counters under `prefix_cache`. Set `--prefix-cache off` to disable
the cache.

#### Hy4 prefix reuse

With the default `--prefix-cache radix`, Hy4 and Hy4.1 Flash resume at the
last matching 512-token boundary with a complete snapshot, leaving at least
one token to evaluate. Images match by content and position. The next request
reads text generated by the previous turn again.

Hy4.1 Flash stores global keys and the index for every full chunk (14.25 MiB).
It also stores the sliding window (33.75 MiB) at the first four and last two
full chunks of a prompt. When conversations diverge between snapshots, the
first request on the new branch reads from an earlier snapshot and saves the
window at the last shared chunk. Later branches can resume there.

The cache budgets both parts together, leaving 8 GiB of system memory free.
When room runs out, also for a new request, it drops old windows and the least
recently used chunks that nothing continues from. A prompt that is read again
puts a dropped window back. Set `--prefix-cache off` to disable reuse.

#### NemoChonk prefix reuse

With the default `--prefix-cache radix`, NemoChonk saves its recurrent state at
512-token positions of a prompt, always including the last one, and shares the KV
pages before them. A prompt that ends less than 32 tokens behind that position also
has the one before saved, because the next turn may render its end differently. Prompts
that share a system text of 512 tokens or more also have the end of the shared part
saved, when the second of them comes or while it waits. Requests that arrive at once
are then read one after another, so that the later ones can go on from there. A
prompt continues from the longest stored position it starts with. The states use up
to a quarter of the free device memory, at most 32 GiB, with 28 MB each on Nano and
59 MB on Flash. Earlier turns of a conversation go first, then the least recently
used. The pages belong to the KV pool, which takes them back when running requests
need them. Set `--prefix-cache off` to disable the cache.

#### Muse Glimmer prefix reuse

Muse Glimmer serves one request at a time from a single resident KV cache, and
with the default `--prefix-cache radix` that cache is kept between requests. A
prompt that starts with the cached tokens (for example the next turn of an
agent conversation, which repeats the earlier turns) prefills only the rest.
Reuse resumes at the 1,024-token prefill-chunk boundary at or below the end of
the shared prefix, so at most 1,023 cached tokens are recomputed, and the
result is bit-identical to a fresh prefill when the reused rows were
themselves prefilled. Rows written during ordinary decode are reused too; they
hold the same tokens with decode arithmetic. Rows written while checking drafts
in INT8 are not, so the next turn reads that answer again. Images are matched by their content.

Before another prompt overwrites the resident cache, its full chunks are copied
to a store, and they come back when a later prompt needs them. Conversations
that take turns therefore keep their prefixes, and one conversation on its own
is never copied. The store holds up to 8 GiB (about 53 KB per token, or 150,000
tokens), or a quarter of the free device memory if that is less, and drops the
least recently used chunks first.

AR and DFlash requests share the cache. The drafter only reads its last window
of 2,048 tokens. Up to 1 GiB of those rows are stored the same way; where they
are missing, for example after a sampled request, only that window is prefilled
again.
`usage.prompt_tokens_details.cached_tokens` reports each request's reuse.
Set `--prefix-cache off` to prefill every request from scratch.

For debugging at long context, `generator.save_context(directory)` writes the
cached KV (target, plus the drafter's rows when it holds the same prefix) and
`generator.load_context(directory)` restores it. A later prompt that starts
with the snapshot's tokens then skips that prefill. A 256K-token snapshot is
about 14 GB. `scripts/muse_glimmer_context_profile.py --context-dir DIR` uses
this to profile long contexts without repeating the prefill.

## Examples

### Text completion

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen-paro",
    "prompt": "Hello, hipEngine.",
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

### Exact-token completion

`LLM.generate_detailed()` accepts either text prompts or exact token-ID rows.
The completion endpoint mirrors the OpenAI token-array forms: `prompt: [1, 2]`
is one row and `prompt: [[1, 2], [3, 4]]` is a prompt batch. Token rows are
validated as non-empty, non-negative integer sequences and bypass both PARO and
GGUF tokenizers.

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen-paro",
    "prompt": [133935, 158931, 13606],
    "max_tokens": 128,
    "temperature": 0.0,
    "ignore_eos": true
  }'
```

Exact-token requests support live `stream=true` SSE for one row and buffered
SSE for multiple rows while preserving the token IDs without retokenization.
They continue to reject `echo`, `continuation_id`, and `session`.
Non-streaming responses bind the accepted input without echoing its contents:

```json
{
  "schema_version": 1,
  "input_type": "token_ids",
  "prompt_token_ids_sha256": ["<sha256>"],
  "prompt_tokens": [512],
  "total_prompt_tokens": 512
}
```

This object is at `hipengine.prompt_token_accounting`; exact non-streaming
outputs remain at `hipengine.token_accounting.choice_generated_token_ids`.
Streaming token counts and timing are available with
`stream_options.include_hipengine`; when the backend supplies cumulative exact
IDs, the final SSE done choice also includes
`choices[].hipengine.generated_token_ids` and `generated_tokens`. The field is
omitted rather than retokenized when unavailable. Capabilities advertise the
prompt contract under `features.exact_token_prompts` and the SSE surface under
`features.stream_metadata.choice_generated_token_ids`.

### Silent streams

Reading a long prompt or waiting for another request can take minutes. A stream
with nothing to send for 15 seconds sends the comment line `: keepalive`, so that
clients and proxies with an idle timeout stay connected. Event-stream parsers
ignore comments. A buffered response cannot do this; stream long requests.

### Images in a conversation

Hy4.1 Flash, NemoChonk Nano and Flash, and with `--vision-model` Qwen4-35B, Flash-Next,
Muse Glimmer and Gemma 4 read images in any message, as many as fit the context. Such
requests are ordinary chat requests: streaming, tools, structured output, `n`, logprobs and sessions work as
they do for text. An agent can return a screenshot after a tool call and send the
whole conversation again on each turn.

```json
{"role": "user", "content": [
  {"type": "text", "text": "Attached image(s) from tool result:"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}
```

- **Formats:** PNG, JPEG, WebP and the first frame of a GIF, inline as a base64
  data URL. Remote URLs are not fetched. Photographs are turned upright by their
  EXIF orientation, and transparent areas become white.
- **Size:** up to 16,777,216 pixels and 64 MiB per image (`--vision-max-pixels`,
  `--vision-max-image-bytes`). The model resizes an image to its own limits.
- **Tokens:** an image takes prompt tokens according to its size.
  `usage.prompt_tokens`, `count_tokens` and `fit_context` include them.
- **Reuse:** stored prompt prefixes match images by content, and an image inside a
  reused prefix is not encoded again. The rows of recent images, up to 512 MiB in
  host memory, serve an image that the end of a stored prefix cuts.
- **Time:** a new image is encoded once. On `gfx1151` that takes 0.4 s at 1024x1024 on
  Qwen4-35B, 0.3 s at 1280x800 on Hy4.1 Flash, 0.7 s at 896x896 on NemoChonk and 0.2 s
  on Gemma 4, which reads every image at about 280 tokens. The
  encoder of Muse Glimmer does not use matrix instructions yet and takes about 10 s at
  1280x800.
- **Drafting:** Qwen4-35B, Flash-Next, NemoChonk, Hy4.1 and Gemma 4 draft for prompts with
  images as for others. On Muse Glimmer such a prompt uses ordinary decoding, and a request that
  asks for drafts is refused.
- **Continuation handles** are not offered for a prompt with images.

`GET /v1/hipengine/capabilities` reports this under `features.multimodal`. Other
vision models take the images of a single user message, as below.

<a id="qwen4exp-bounded-multimodal-chat"></a>
### Images and videos with Qwen4-35B and Flash-Next

Start the server with the vision file of the same model:

```bash
hipengine serve --model /path/to/UD-Q4_K_XL \
  --backend hip_gfx1151 --vision-model /path/to/mmproj-BF16.gguf
```

[Images in a conversation](#images-in-a-conversation) says what a request may contain. An
image takes one token per 32x32 pixels. It keeps its shape and is read at 64 to 2,048
tokens: smaller ones are enlarged to about 256x256 pixels, and larger ones than full HD
(1920x1080) shrink to about 2 megapixels. The file of another model is refused at load.

A `video_frames` part holds a list of images of one size as `frames`, which are read in
pairs: each pair takes the tokens of one image. `LLM.generate_multimodal_detailed` takes
RGB arrays, or `{"items": [{"type": "image" | "video", "data": ...}]}`.

The first image loads the encoder, 1.9 GB with its buffers. If less than four times that is
free, its weights stay in host memory and each image takes longer.

### Chat completion

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen-paro",
    "messages": [
      {"role": "system", "content": "Be concise."},
      {"role": "user", "content": "What is hipEngine?"}
    ],
    "max_tokens": 128,
    "temperature": 0.0
  }'
```

### Song generation

A model that declares the `song` surface serves `POST /v1/audio/songs` instead of
the text endpoints. YuE2 is the current example; see
[model-cards/MODEL-YUE2.md](model-cards/MODEL-YUE2.md).

```bash
hipengine serve \
  --model ~/models/YuE2-3B \
  --vae-model ~/models/YuE2-Vae \
  --served-model-name yue2

curl -sS http://127.0.0.1:8000/v1/audio/songs \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "yue2",
    "style": "warm acoustic pop, brushed drums, female lead",
    "lyrics": "[verse]\nStreetlights hum a quiet tune\n[chorus]\nWe are the echo in the room"
  }' \
  --output song.wav
```

`--vae-model` (or `HIPENGINE_YUE2_VAE_DIR`) names the companion decoder
checkpoint. Without either, hipEngine looks for the `m-a-p/YuE2-Vae` snapshot in
the local Hugging Face cache and reports a missing decoder by name. The server
builds the pipeline during startup, so `/ready` returning 200 means the first
request is served without a load.

| Field | Default | Meaning |
| --- | --- | --- |
| `style` | required | Free-text style description. |
| `lyrics` | required | Song lyrics with optional `[verse]`/`[chorus]` section tags. |
| `cot` | `full` | Planning mode: `full` (melody plus sections), `melody` (melody only), or `off` (none). |
| `abc` | — | An external ABC score, used in the `melody` and `full` modes. |
| `seed` | `831001` | Sampling seed. |
| `steps` | `32` | Override the product's ODE step count (reported as `ode_steps.default` in the capabilities manifest). Fewer steps trade fidelity for time. |
| `cfg_scale` | model default | Classifier-free guidance scale. |
| `request_id` | `song` | Filename-safe id, returned as the `Content-Disposition` filename and echoed in the response. |
| `response_format` | `wav` | `wav` returns the audio; `json` returns the same audio as base64 plus the plan, the semantic token count, the truncation flags, the checkpoint identities, and the timing. |

A `wav` response carries the audio with these headers:

| Header | Meaning |
| --- | --- |
| `X-Hipengine-Request-Id` | The pipeline's request id, unique per generation. |
| `X-Hipengine-Frames` | Semantic frames generated. |
| `X-Hipengine-Duration-Seconds` | Audio duration in seconds. |
| `X-Hipengine-Latent-Identity` | sha256 of the latents. |
| `X-Hipengine-Audio-Identity` | sha256 of the decoded audio. |
| `X-Hipengine-Generation-Seconds` | Wall-clock time the request took. |

The two identities make a repeat run comparable, and they are not advisory: the
same request, seed, and settings on the same hardware return byte-identical audio
with the same two identities. The truncation flags in the `json` form report
whether the plan or the semantic decode stopped at its cap rather than at its own
end.

A song takes minutes rather than seconds, so this endpoint is not part of the
batched text path: one request runs at a time, a concurrent request is a
retryable 429, and a client that disconnects stops the pipeline between stages.
The capabilities manifest reports the endpoint under `song_generation`, with
`loaded: true` once the resident pipeline is built.

### Logprobs

Non-streaming completions accept OpenAI-style `logprobs: N` and return
`choices[].logprobs` with `tokens`, `token_logprobs`, `top_logprobs`, and
`text_offset`. Non-streaming chat accepts `logprobs: true` plus optional
`top_logprobs: N` and returns `choices[].logprobs.content` entries. Requests for
logprobs are routed through the host-logits metadata path so the selected token
logprob/top candidates are based on the same processed logits used for sampling.
When chat output contains Qwen `<think>` spans, chat logprobs are attached only
to visible assistant `content` / streamed `delta.content` token spans;
`reasoning_content` does not receive OpenAI `logprobs.content` entries.
For completion `echo+logprobs`, the echoed prompt is represented as a prefix
entry with `null` logprob, generated-token offsets are shifted accordingly, and
`hipengine.omitted_token_logprobs[]` reports reason
`prompt_logprob_unavailable` for that prefix entry.
Streaming requests with logprobs use a buffered detailed-generation path by
default so SSE chunks can carry logprob metadata; ordinary streams without
logprobs remain live token/chunk streams. Engines that explicitly advertise
`supports_stream_logprobs` may instead return live completion/chat stream chunks
with per-chunk token metadata, advertised as
`features.logprobs.live_chunk_metadata=true`; the bundled PARO/GGUF c=1
host-sampled stream paths emit that metadata for logprob requests, and so does
the shared loop of Hy4 and dense Llama. If a backend
response path cannot provide token metadata for a logprobs request, the server
returns HTTP 501 `unsupported_feature` with `error.param="logprobs"`. The
capabilities manifest reports this under
`features.logprobs.requires_backend_token_metadata` and
`features.logprobs.missing_backend_metadata_error`. If token metadata is
present but a generated token's selected score was not emitted, the standard
OpenAI-compatible `logprob` / `token_logprobs` value remains `null` and the
same `choices[].logprobs` object includes
`hipengine.omitted_token_logprobs[]` with token index, nullable token id, text,
and a stable reason such as `backend_omitted_logprob`; the capabilities manifest
lists stable reason strings under `features.logprobs.omission_reasons`.
OpenAI-compatible chat `logprobs.content` remains visible-content only; when a
live or buffered stream can map reasoning-token metadata to a reasoning delta,
opt-in stream metadata carries
`choices[].hipengine.reasoning_logprobs`, advertised as
`features.logprobs.chat_reasoning_private_stream_metadata`. Live deltas held
until the reasoning parser finishes also use retained live source-chunk token
metadata when the held text maps cleanly across those chunks.

### Routing metadata

Successful non-streaming `/v1/completions` and `/v1/chat/completions`
responses include a top-level `hipengine.routing` extension. In the current
single-model server it reports the requested model, served model,
`fallback_used: false`, `policy: "single_model_exact"`, loaded model count, and
`multiple_models: false`.

Wrong-model requests fail before generation with `model_unavailable` and include
the same single-model route policy under `error.hipengine.routing`, plus
`matched: false`, `configured_model`, and `reason: "model_unavailable"`.
Context-overflow errors include `error.fit_context` and, after the requested
model has matched, `error.hipengine.routing` with `matched: true` and
`reason: "context_overflow"`. Stateful chat requests that set
`session.context_overflow_policy` to `new_session` or
`truncate_oldest_visible` use the same preflight decision as
`/v1/hipengine/fit_context`; if no valid current request or retained suffix can
fit, the error keeps the requested `clear_policy` and reports
`would_reset_session` / `would_truncate` as false.
Admission rejections such as generation queue cap or chat-session cap failures
use `engine_busy`; when they occur after the served model has matched, the
payload includes `error.hipengine.routing` with `matched: true`,
`reason: "engine_busy"`, and an `overload_source`.
Unsupported grammar/guidance fields (`grammar`, `guided_grammar`, and
`guided_decoding_backend`) are rejected before generation with
`unsupported_parameter`; after the served model has matched, the payload includes
`error.hipengine.routing` with `matched: true`,
`reason: "unsupported_grammar"`, the rejected `unsupported_field`, and
`unsupported_capability: "grammar"`.

### Streaming usage and hipEngine metadata

Both completion endpoints accept OpenAI-compatible `stream_options`. Set
`"stream_options": {"include_usage": true}` with `"stream": true` to request a
final SSE payload with `choices: []` and `usage` before `data: [DONE]`.

Set `"stream_options": {"include_hipengine": true}` to request hipEngine
extension metadata on SSE payloads. Each payload gets a top-level `hipengine`
object with `metadata_version`, `event`, and `timing.elapsed_ms`. After the
first generated chunk, timing also includes server-measured `ttft_ms`. On live
streams, final done/usage payloads can include `decode_elapsed_ms` and
`decode_tokens_per_second`: the interval runs from the first to the last
token-bearing chunk and counts only tokens delivered after the first chunk.
A rate requires known counts at both ends and a positive interval. Terminal SSE
flushing is excluded. Buffered responses omit this decode rate, including a
completed backend chunk split into reasoning/content fragments; their flush
speed is not model throughput. Backend phase timing remains available separately.
The top-level `hipengine` object also
includes backend `GenerationTelemetry.timing` values with a `backend_` prefix
when a live stream chunk or final buffered response provides them, for example
`backend_prefill_ms` and `backend_decode_ms`. It also includes `routing`
metadata for the current single-model exact route. Choice chunks also get
`choices[].hipengine.phase` (`think`, `answer`, `tool_call`, `structured`, or
`done`) when a phase is known. A final done choice gets the cumulative
backend-authored `generated_token_ids` and `generated_tokens` when its final
`GenerationStreamChunk` or buffered `GenerationOutput` supplies exact IDs.
These IDs describe the measured response even when validated tool arguments are
published later as buffered fragments; they do not imply one public event per
model token or make public-fragment ITL exact. Structured phases are
server-authored final metadata for buffered result-validation streams; they are
not decode-time grammar enforcement. When the served engine exposes
`count_tokens`, live and buffered stream deltas also include
`choices[].hipengine.tokens` with
`delta_tokens`, cumulative `streamed_tokens`, and phase counters such as
`reasoning_tokens` / `answer_tokens`; final choice chunks include usage-derived
`prompt_tokens`, `completion_tokens`, and `total_tokens` in the same object.
Those token-bearing chunks also include a canonical
`choices[].hipengine.decode_state` snapshot with row index, step index, phase,
prompt/generated token counts, continuation eligibility, and sampler/processor
metadata when the backend provides it (`active_processors`,
`sampler_fast_path_blockers`, `sampler_fallback_reason`, `sampler_mode`,
`full_vocab_logits_d2h`, `logits_d2h_bytes`, `execution_path`,
`native_compact_prefill`, `native_caware_decode`, `serial_decode_fallback`, and
`native_sampler_rows`).
`logits_d2h_bytes` is the per-token full-vocabulary logits vector readback size
when known, not a cumulative transfer counter. Current PARO/GGUF host-logits
sampled paths report `full_vocab_logits_d2h=true` with the known vector byte
size; PARO c=1 and env-enabled c>N serial per-slot native GPU sampler routes
report `false` and `0`.
PARO scheduler-owned c>N paths report `execution_path` plus the native packed
prefill / c-aware decode / serial fallback / native sampler-row flags when that
metadata is known.
For engines that yield detailed stream chunks with backend `GenerationTelemetry`,
the choice-level `decode_state` is the backend-authored snapshot; server-derived
stream token counters remain available beside it under `choices[].hipengine.tokens`.
Backend-authored `GenerationTelemetry.timing` remains unprefixed under
`choices[].hipengine.timing` and is mirrored with `backend_` prefixes under the
top-level stream timing object for the same SSE event.
If the final live `GenerationStreamChunk` carries backend-authored
`finish_details`, the final choice chunk uses those details and maps the public
`finish_reason` from them unless server post-processing, such as stop-string
trimming or tool/structured validation, overrides the result.
Buffered SSE paths that run detailed generation, such as completion `echo`
streaming, chat `n>1`, logprob streaming, and result-validation buffering,
preserve backend `GenerationOutput.telemetry` on the final choice `done` chunk.
When tokenizer counting is available, buffered deltas also inherit stable backend
decode-state metadata from that final telemetry, including sampler mode,
processor/fallback blockers, logits-readback state, and scheduler execution-path
flags, while keeping phase and token counts server-derived for the emitted
chunk. Buffered tool/reasoning/structured delta token counts are parsed from the
chunks the server emits, not authoritative decode-loop grammar state; final
backend fields such as selected forced-token state, pending post-thinking
forced-token queues, sequence-completion repair policy, stop suffixes, budget
pressure, and backend timing/usage remain final-chunk metadata unless the
backend emits live `GenerationStreamChunk` telemetry for the token.
For buffered `/v1/completions` streams, plain answer/reasoning buffered
`/v1/chat/completions` streams, plain chat content streams with logprobs,
validated structured chat content streams, and validated tool-call argument
spans that can be mapped back to the raw tool-call block, if detailed backend
generation reports
`engine_or_wrapped_generator.last_batch_generation.scheduler_token_chunks` for
a single HTTP request and the scheduler chunk text exactly reconstructs each
public choice text, the server emits those scheduler chunks as individual
public SSE deltas or `delta.tool_calls` argument fragments. Public
OpenAI-compatible `logprobs.content` remains visible-content only; reasoning
deltas with mapped live or scheduler logprobs carry hipEngine-private
`choices[].hipengine.reasoning_logprobs` when `stream_options.include_hipengine`
is enabled. Chat requests with structured-output validation failures, invalid
tool calls, tool outputs whose arguments cannot be mapped safely, or scheduler
logprob chunks that cannot be mapped to emitted content/reasoning deltas keep
the conservative buffered parser path. If the server batcher coalesced separate
HTTP requests into one backend batch, or if the scheduler chunks no longer match
the public post-processed text, the stream falls back to the conservative
one-delta-per-choice buffered behavior.
If an engine explicitly advertises `supports_stream_many` and implements
`stream_many_detailed`, plain `/v1/chat/completions` requests with `n > 1` can
forward runtime-native live chunks before the full batch completes. Each backend
chunk must carry `GenerationTelemetry.decode_state.row_index`, and the server
uses that row index to emit OpenAI-compatible choice deltas for the matching
`choices[].index`. This live c>N path is intentionally limited to chat streams
without tools, structured-output validation, logprobs, stop strings, or
continuation resume; those request shapes keep the buffered parser/validation
paths above.
Final choice chunks include the same `finish_details` under
`choices[].hipengine.finish_details`, and usage chunks mirror usage under
`hipengine.usage`. When the served engine exposes KV pool stats, final
done/usage chunks also include top-level `hipengine.kv_pool` with sanitized
server-observed `current_bytes`, `high_water_observed_bytes`, grow/shrink
event counters, `grow_failures`, `free_pages`, and `refcounted_pages`.
Streaming error chunks use top-level `hipengine.event: "error"` and include
`choices[].hipengine.finish_details` when structured finish details are
available.

The `/v1/hipengine/capabilities` manifest reports the same extension under
`features.stream_metadata`, including metadata version, event names, timing
field names plus the `backend_*` namespace for backend-authored timing, the
`choice_generated_token_ids=done_event_when_backend_supplies_exact_ids`
surface, token-accounting/decode-state scopes (`live_delta`, `buffered_delta`,
and `final_choice` when tokenizer counting is available), and
backend telemetry scopes (`live_chunk`, `buffered_delta_safe_decode_state`, and
`buffered_done`) for engines that emit `GenerationStreamChunk` or
`GenerationOutput` telemetry. `features.stream_metadata.live_many_chunks`
advertises the optional runtime-native c>N chat stream hook, whether it is
currently available for the served engine, the required row-index metadata, and
the conservative safe request shape. `features.stream_metadata.buffered_scheduler_chunks`
lists the public surfaces where
`engine_or_wrapped_generator.last_batch_generation.scheduler_token_chunks` can
be replayed (`completion_delta`, answer/reasoning chat deltas, reasoning chat
deltas with private hipEngine logprobs, visible chat content-logprob deltas,
validated structured content deltas, and validated tool-call argument deltas),
plus the fallback conditions that force conservative buffering. When
`stream_options.include_hipengine=true`, invalid or unmappable buffered
tool-call scheduler chunks and unmappable scheduler logprob chunks are not
forwarded as public deltas, but final done choices can include sanitized
`choices[].hipengine.withheld_scheduler_tool_chunks` or
`choices[].hipengine.withheld_scheduler_logprob_chunks` metadata with the
failure reason, chunk counts, byte lengths, a SHA-256 text hash, a
raw-text-match boolean, and scheduler execution-path names. It also reports
the optional
backend-authored field vocabulary under
`features.choice_telemetry.decode_state_fields`.

Cache budget pressure, per-request KV-byte deltas, and
backend-authored per-phase token metadata are omitted until the runtime exposes
those signals. Prefix-cache hit/miss is reported under
`usage.prompt_tokens_details.cached_tokens` and
`choices[].hipengine.diagnostics.prefix_cache`.

### Exact generated-token accounting

`GenerationOutput.generated_token_ids` is the authoritative completion-token
sequence for non-streaming generation. `GenerationStreamChunk.generated_token_ids`
is the optional cumulative sequence through that live chunk; when present on
the final chunk, it is the authoritative SSE response sequence. Qwen3.5/Qwen3.6
PARO and GGUF generators populate exact output IDs for greedy, sampled, packed,
serial-fallback, and speculative MTP results, including a known-empty tuple when
`max_tokens=0`; the GGUF live/resident stream paths also carry cumulative IDs.

When every choice carries exact IDs, non-streaming completion and chat responses
include `choices[].hipengine.generated_token_ids` and `generated_tokens`, plus a
top-level `hipengine.token_accounting` object:

```json
{
  "choice_generated_token_ids": [[101, 102], [201]],
  "choice_generated_tokens": [2, 1],
  "total_generated_tokens": 3,
  "retokenized_visible_tokens": 2
}
```

In that case OpenAI-compatible `usage.completion_tokens` is the sum of the
exact ID lengths across every choice, including `n>1`. Prompt usage continues
to use the model tokenizer/counting hook for text input; exact-token input uses
the supplied row lengths and emits `hipengine.prompt_token_accounting` hashes
and counts. `retokenized_visible_tokens` is an
optional decoded-text diagnostic and is never an authoritative throughput
denominator; decoded text can merge or split tokens when encoded again.
Backend generated IDs/counts describe work produced in the current request,
including tokens later hidden by a server-side stop-string or structured-output
validation. A legacy generator that does not provide exact IDs retains the old
retokenized usage fallback and omits `hipengine.token_accounting`, so benchmark
harnesses can fail closed instead of treating that fallback as exact evidence.

### Prefix-cache usage

When the backend reports per-request prefix-cache reuse, the OpenAI-compatible
`usage` carries the vLLM-compatible cached prompt-token count:

```json
{
  "usage": {
    "prompt_tokens": 1035,
    "completion_tokens": 24,
    "total_tokens": 1059,
    "prompt_tokens_details": {
      "cached_tokens": 1024
    }
  }
}
```

`prompt_tokens` stays the full prompt length; `cached_tokens` is the subset of
it that the prefix cache served, summed from backend `prefix_cache`
diagnostics (`reused_tokens`) and clamped to the prompt it came from. A request
whose cache was consulted and missed reports `cached_tokens: 0`. A request whose
outputs carried no prefix-cache telemetry omits `prompt_tokens_details`
entirely, because a zero there would describe a cache nobody consulted. The
field appears wherever a response carries backend generation telemetry: both
blocking endpoints and single-choice streams, whose last chunk always carries
the diagnostics of the complete result. Multi-choice streams that do not
carry per-row backend telemetry omit it.

The per-request prefix-cache block itself is available under
`choices[].hipengine.diagnostics.prefix_cache` when
`stream_options.include_hipengine=true`. It reports `mode`, `block_size_tokens`,
`eligible`, `lookup`, `hit`, `matched_tokens`, `reused_tokens`,
`avoided_prefill_tokens`, `executed_prefill_tokens`, `reused_pages`, the source
that served the match, `fallback_reason` when the cache was not used, and
resident cache size in entries, pages, and bytes. `hipengine chat` reads it to
show per-reply prefill, decode, and cached-token stats and to run `/bench`.

### Speculative MTP usage and effective-state reporting

When a request is served through the speculative MTP route, the OpenAI-compatible
`usage.completion_tokens_details` carries vLLM-compatible draft acceptance
counts so standard spec-decode tooling works unchanged:

```json
{
  "completion_tokens_details": {
    "accepted_prediction_tokens": 17,
    "rejected_prediction_tokens": 3
  }
}
```

`accepted_prediction_tokens` is the number of draft tokens the MTP target
accepted and `rejected_prediction_tokens` is the number it rejected, summed
from ownership-bearing backend `GenerationTelemetry.timing` payloads. Copied
batch-timing payloads with `timing_owner=false` are ignored. The fields are
present in non-streaming responses, including zero-draft MTP requests, and
non-MTP requests omit both fields. The same counts appear in the usage event of
an MTP SSE stream, taken from the terminal owner-bearing chunk; streaming MTP
is advertised as `streaming_compatible=true` and serves the speculative route
directly.

The per-request effective MTP state is also reported in the top-level
`hipengine.speculative_mtp` extension of non-streaming completion and chat
responses:

```json
{
  "speculative_mtp": {
    "effective_route": "speculative_mtp",
    "used": true,
    "draft_tokens": 20,
    "accepted_draft_tokens": 17,
    "rejected_draft_tokens": 3,
    "acceptance_rate": 0.85,
    "draft_cycles": 5,
    "mtp_output_tokens": 20,
    "ar_output_tokens": 5,
    "output_accounting": {
      "completion_tokens": 25,
      "mtp_output_tokens": 20,
      "ar_output_tokens": 5,
      "ar_output_tokens_in_cycles": 0,
      "mtp_coverage": 0.8,
      "mtp_output_tokens_explained_by_cycles": 20,
      "unexplained_mtp_output_tokens": 0,
      "speculative_cycles": 4,
      "reconciled": true,
      "reconciled_reasons": []
    },
    "selected_depth_histogram": {"0": 1, "3": 4},
    "fallback_event_counts": {"target_graph_context_bucket_miss": 4},
    "fallback_event_total": 4,
    "fallback_reason": "target_graph_context_bucket_miss",
    "first_fallback_position": 21
  }
}
```

`used` reports that the request took the speculative route; it is **not** proof
that every token came from a speculative cycle. `mtp_output_tokens` counts the
visible tokens emitted by accepted speculative cycles and `ar_output_tokens`
counts every other emitted token (including the target-prefill root token),
with `ar_output_tokens = completion_tokens - mtp_output_tokens` always holding.
Because that identity holds by construction, `output_accounting.reconciled` is
decided by independent checks rather than by it: `mtp_output_tokens` may not
exceed `mtp_output_tokens_explained_by_cycles` (one verified token per committed
speculative cycle plus its accepted drafts, which
`unexplained_mtp_output_tokens` reports as a signed shortfall or excess),
speculative output requires committed cycles, and `ar_output_tokens_in_cycles`
may not exceed `ar_output_tokens`. `reconciled_reasons` names every failed check
and is empty when the split is attributable. A response that reports five
completion tokens, three speculative ones and ninety-nine in-cycle
autoregressive ones satisfies the arithmetic and fails here.
`selected_depth_histogram` keys the number of admitted candidates per cycle, so
a `"0"` bucket records a cycle that ran autoregressively inside an otherwise
speculative request. `output_accounting.ar_output_tokens_in_cycles` counts the
autoregressive tokens emitted while the request was still owned by the
speculative plan; the rest of `ar_output_tokens` was emitted after the request
left the plan. `fallback_event_counts` counts non-speculative **steps and
refusals** by planner reason (with `fallback_event_total` their sum) and
`fallback_reason` names the most frequent one; these are event counts, not token
counts, and are never comparable to `ar_output_tokens`. Per-reason *token*
attribution comes from `output_accounting.span_accounting.ar_tokens_by_reason`,
which is present only when the server runs with `HIPENGINE_MTP2_OUTPUT_SPANS=1`.
`first_fallback_position` is `null` when speculation covered every token after
the prompt root, `0` when it covered none, and the emitted-token index of the
first non-speculative token after speculative output otherwise.

With `HIPENGINE_MTP2_OUTPUT_SPANS=1` the backend also records one committed
output span per non-speculative step and per speculative cycle — execution mode,
the planner reason it ran under, the emitted-token position it starts at, and
its token count — and reports them as `output_accounting.span_accounting`:
`tokens`, `mtp_tokens`, `ar_tokens`, `ar_tokens_by_reason`, `contiguous`,
`covers_completion`, and the two match flags. Those spans must tile the emitted
output (allowing the prompt root token to precede the first span) and agree with
both counters, so a failure means the split cannot be traced back to what the
backend committed. The switch is off by default because the span list grows with
the cycle count.

`hipengine.generation_shape.route` records the selected scheduling route;
`effective_route` and `used` are derived from ownership-bearing backend
telemetry. A request that neither asked for speculation nor ran a speculative
route may carry this summary with `effective_route="default"`, `used=false`,
and zero counts; what it never does is claim drafts, cycles, or a provider it
did not use. An MTP execution path remains `used=true` even when it proposes zero
drafts, in which case `acceptance_rate` is `null`. If an MTP-selected request
realizes backend K0 before mutation, the compact summary reports
`effective_route="default"`, `selected_route="speculative_mtp"`, `used=false`,
and `decision_reason="backend_k0_fallback"`, with `fallback_reason` naming the
specific refusal (for example `target_context_k0`) instead of collapsing every
refusal into the compatibility label; it does not claim MTP usage or increment
MTP request metrics. Speculative Generation-2 streaming publishes
canonical token IDs and attaches model-tokenizer text to each committed event;
blocking and stream text/IDs are byte-exact on the qualified C1 scope. Requests
with `stream_options.include_hipengine` expose per-choice backend telemetry.
For a selected MTP or K0 request, the terminal SSE choice also reports
`generation_shape` and the same compact `speculative_mtp` summary as blocking;
the usage event includes accepted/rejected prediction tokens from the terminal
owner. Plain non-MTP streams retain their existing compact shape. Auto fallback
additionally reports `requested_route` and `decision_reason`; realized MTP
reports its explicit thinking policy/control mode.

Direct response usage, `hipengine.speculative_mtp`, generation-shape, and
backend cycle records are the campaign's authoritative evidence. When enabled,
the optional `--metrics prometheus` endpoint mirrors cumulative MTP counts for
operators but is not an RF4/RF6 dependency:
`hipengine_mtp_requests_total`, `hipengine_mtp_draft_tokens_accepted_total`,
`hipengine_mtp_draft_tokens_rejected_total`, a cumulative
`hipengine_mtp_draft_acceptance_rate` gauge, and a static
`hipengine_mtp_serving` gauge (1 when the server's effective MTP route is
enabled for the loaded engine, 0 otherwise). Eager startup logs the effective
state on one line once the model is resident, e.g. `EFFECTIVE_MTP:
serving=enabled engine_supported=True default_enabled=True policy=enabled
thinking=hint`. Lazy startup first reports `serving=pending
engine_supported=unknown` and logs the loaded engine's effective state once the
first request prepares the model. Either way exactly one line states a resolved
state, emitted when the engine resolves its generator rather than while the
model is still loading.

### Choice telemetry

Non-streaming completion and chat choices include `choices[].hipengine` when the
backend returns `GenerationTelemetry` or exact generated token IDs. This
extension mirrors the backend-authored `decode_state` snapshot, optional
backend-authored `timing` and `usage` payloads, and the final `finish_details`,
giving agent harnesses access to row index, prompt/generated token counts,
sampler mode, active processors, fast-path blockers, scheduler execution path,
native/serial fallback state, stop suffix state, forced-token queue state, and
budget pressure when those fields were authored by the generation loop.
Exact-ID-only choices contain `generated_token_ids` and `generated_tokens`; the
field is omitted when the backend or fake engine provides neither telemetry nor
IDs.

Every emitted `timing` map also declares `timing_scope`, `group_rows`, and
`timing_owner`. Unscoped backend timing is normalized to a one-row `choice`
payload owned by that choice. A copied packed/group wall uses
`timing_scope="batch"`, a stable `batch_id` shared by every participating
choice, the number of rows covered by that wall, and exactly one
`timing_owner: true`; consumers must deduplicate batch timing by `batch_id` and
ignore non-owner copies. These
fields describe timing ownership, not HTTP concurrency or speculative verifier
width; those shapes are reported separately when available.

### Generation shape telemetry

Successful non-streaming completion and chat responses include
`hipengine.generation_shape` schema v1. It keeps queue admission and model work
as separate dimensions:

```json
{
  "schema_version": 1,
  "route": "speculative_mtp",
  "route_cap": {"scope": "queue_requests", "value": 4, "applied": true},
  "queue_group": {
    "id": "queue-...",
    "request_count": 4,
    "prompt_rows": 4,
    "item_index": 0,
    "item_prompt_offset": 0,
    "item_prompt_rows": 1
  },
  "backend_groups": [
    {
      "id": "backend-...",
      "call_index": 0,
      "prompt_offset": 0,
      "input_rows": 4,
      "actual_group_rows": [4],
      "max_actual_group_rows": 4,
      "verifier_rows": 12
    }
  ],
  "verifier_rows": 12
}
```

`route_cap.value` limits compatible queued HTTP requests, not choices, prompt
rows, backend width, or verifier rows. `queue_group` identifies the coalesced
request group and this response's prompt slice. `backend_groups` records every
actual generator call, including any scheduler partitioning within that call.
`verifier_rows` counts verification rows reported by that call. Zero can mean
non-speculative work **or** a generator call that does not publish verifier
rows; it does not prove that MTP did not run.

Independent MTP requests enter the shared resident scheduler separately, so
`queue_group` and `backend_groups` can each report one row even when the
scheduler batches work across those requests. For GGUF MTP2, inspect
`choices[i].hipengine.diagnostics.specdec2_mtp2.physical_execution` instead:

- `proposal_batch_calls` counts batched proposal launches;
  `proposal_rows_histogram` maps physical proposal width to launch count.
- `target_pass_count` counts recorded target passes, including singleton passes
  on the staged adapter; `target_batch_calls` counts batched calls.
- `target_rows_histogram` maps packed target **token-row** width to pass count.
  Its width includes each request's seed plus draft rows, not just requests.

The histograms describe only batched paths; an empty histogram with positive
`target_pass_count` means singleton target work occurred. Each participating
request records shared calls, so do not sum these counts across responses as
if they were distinct GPU launches. Zero counters do not prove that no work
occurred on an adapter without pass recording. Backends without these fields
omit `physical_execution` rather than reporting an inferred width.

The object is repeated on every response participating in one queue group so a
client harness can validate complete item indices/slices and deduplicate by
`queue_group.id`. Direct logprob requests bypass queue coalescing and report
`route_cap.applied=false`. Streaming does not yet emit this group-level object;
the capabilities manifest reports that limitation explicitly.

Automatic decisions add `route_decision` to the same object. It records
`requested_route`, `selected_route`, a stable `reason`,
`realized_group_rows`, `output_horizon_tokens`, the exact-default requirement,
and the evidence artifact. The promoted exact scope reports
`qualified_automatic_c1_b3` and selects `speculative_mtp`; unqualified scopes
select `default` with a stable reason such as `physical_group_not_qualified`,
`resident_capacity_not_qualified`, or `sampling_mode_not_qualified`. Explicit
MTP uses the same typed plan.

Admission is a physical and ownership question: artifact content, backend,
architecture, weight quant, KV storage and layout, realized group width,
resident capacity, candidate depth, sampling mode, and memory fit. Prompt
context, output horizon, session length, and the resolved execution-profile
manifest are reported for provenance but do not gate serving, because they
change with ordinary traffic and with any kernel or variant selection. When
several evidence rows describe the same physical cell, the cell takes the
strongest authorization: an automatic-eligible row wins over an explicit-only
row. See
[`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md#2-capability-admits-evidence-selects).

### Finish details

Completion and chat choices include a hipEngine extension field,
`finish_details`, next to the OpenAI-compatible `finish_reason`. The extension
always contains `reason` and may include `eos_token_id`, `stop_sequence`,
`matched_stop`, `length_limit`, `deadline_exceeded`, `cancelled`,
`forced_close`, `synthetic_tokens`, `reasoning_tokens`, `answer_tokens`,
`tool_call_tokens`, `structured_tokens`, `budget_pressure`, `cache_action`,
`sampler_mode`, `phase`, `continuation_eligible`, and `continuation_id`.

`reason` names one cause. A request `stop` string trimmed on the server sets
`reason: "stop"` and `matched_stop` to the string that matched, and drops the
backend's `eos_token_id`, `length_limit`, and `stop_sequence` from the same
payload: generation may have also reached EOS, but that is not the reported
cause and a second cause field beside `reason` would contradict it.

What ends an answer is not part of its text: neither the model's end token nor
the stop that a request names. This holds for direct calls and the server, with
and without streaming. `generated_token_ids` keeps all tokens, and `logprobs`
have the entries of the text. `min_tokens` holds back only the model's end
token; a named stop always ends the answer. Gemma 4 and Muse Glimmer still
leave their end token in the text of a direct call.

`finish_reason` remains the coarse OpenAI value for compatibility. For example,
backend `reason: "eos"` is exposed as `finish_reason: "stop"` with
`finish_details.reason: "eos"`, while backend `reason: "length"` maps to
`finish_reason: "length"`. Tool-call parsing reports
`finish_reason: "tool_calls"` and `finish_details.reason: "tool_calls"`.
Streaming responses include `finish_details` on the final choice chunk;
ordinary delta chunks are unchanged. When chat tool calls are parsed and the
served engine exposes token counting, tool-call finish details also include
best-effort server post-parse `phase: "tool_call"` plus `reasoning_tokens`,
`answer_tokens`, and `tool_call_tokens` for the final parsed response.

For chat length stops, the server adds best-effort post-parse metadata:
`phase` is one of `reasoning`, `closing_think`, `tool_call`, `structured`, or
`answer`. Deterministic buffered length stops in normal answer text or partial
structured output can return a single-use `continuation_id` with
`continuation_eligible: true`; reasoning, closing-think, tool-call, streaming,
logprob, sampled, and active tool/thinking-budget paths report
`continuation_eligible: false`.

PARO/GGUF detailed generation reports backend finish details for EOS, token
stops, stop sequences, length limits, sampler mode, and host-sampled thinking
hard-close enforcement. When the close sequence was forced, details include
`forced_close: true`, `budget_pressure: "hard_close"`, reasoning/answer token
counts, and the current budget phase. If hard-close enforcement consumes the
whole generation budget before any visible answer token is emitted, the coarse
OpenAI `finish_reason` remains `length` and `finish_details.reason` is
`thinking_budget_exhausted`.

When a backend does not yet provide structured finish metadata, the server emits
the conservative fallback `{"reason": finish_reason}`.

### Continuation handles

For deterministic buffered `/v1/completions` and `/v1/chat/completions`
requests that end by generation length, the server may return a top-level
`choices[].continuation_id` and mirror it in
`choices[].finish_details.continuation_id`. Handles are app-local, single-use,
scoped to the served model, endpoint, tokenizer compatibility metadata,
authenticated bearer principal, and session id. Stateless handles are stored
with a null session id; session-backed chat handles are scoped to the requested
app-local transcript session and require that session to still exist on resume.
Handles expire after 15 minutes and are cleared on server restart.

Resume by sending the returned `continuation_id` to the same endpoint. The
resume uses the stored prompt/rendered chat plus prior generated text, so the
follow-up request must not include a fresh `prompt` or `messages` payload.
Resumes also inherit the stored `response_format` when the follow-up request
omits it. This first implementation re-prefills stored text instead of reusing
resident KV state, and the capabilities manifest reports
`sessions.continuations.resident_state_reuse: false`.

Unsupported resume combinations fail before generation: `stream=true`,
fresh completion `prompt` or chat `messages`, `n != 1`, logprobs, completion
`echo=true`, non-deterministic sampling/logit processors, `ignore_eos=true`,
OpenAI `stop` controls, chat tools,
`parallel_tool_calls`, explicit `response_format` overrides, and
thinking-budget controls such as `reasoning_effort`,
`chat_template_kwargs`, nested `thinking`, and nested `reasoning`. The
capabilities manifest exposes the same contract under
`sessions.continuations.ineligible_when` and
`sessions.continuations.unsupported_resume_fields`.
Unknown or already consumed handles return HTTP 400
`error.code="invalid_continuation"`; expired handles return HTTP 410
`error.code="continuation_expired"`.

### Request deadlines and cancellation

`POST /v1/completions` and `POST /v1/chat/completions` accept `timeout_ms` as a
positive relative deadline in milliseconds. Buffered requests that exceed the
deadline return HTTP 408 with:

```json
{
  "error": {
    "type": "timeout_error",
    "code": "deadline_exceeded",
    "param": "timeout_ms",
    "finish_details": {
      "reason": "deadline_exceeded",
      "deadline_exceeded": true
    }
  }
}
```

Streaming requests send HTTP `200 OK` when the SSE stream starts. If a deadline
expires after that, the stream emits a final error SSE payload with
`finish_reason: "error"` and the same `finish_details`, then emits
`data: [DONE]`. The server also passes the absolute deadline into
`SamplingParams.deadline_at`; PARO/GGUF generation checks it cooperatively at
tokenization, prefill, decode, host-sampling, and graph-replay boundaries.

Client disconnects are checked at the same server await/stream iteration
boundaries. Detected disconnects cancel queued work, mark the generation
`cancellation_token` passed through `SamplingParams`, and use structured
`{"reason": "cancelled", "cancelled": true}` finish details when cancellation
can still be surfaced as an error payload. PARO/GGUF generation checks that
token at the same cooperative boundaries as request deadlines.

Set `HIPENGINE_MAX_QUEUED_REQUESTS` or `--max-queued-requests` to enable an
OpenAI-server generation queue cap. Set `HIPENGINE_MAX_ACTIVE_REQUESTS` or
`--max-active-requests` to limit how many HTTP requests can be coalesced into
one active backend generation batch; overflow remains queued and is still
bounded by the queue cap when configured. Streaming requests use bounded
per-client token queues (`HIPENGINE_STREAM_QUEUE_MAX_CHUNKS`, default 16).
The resident model loop separately keeps a bounded 64-event scheduling buffer
per subscription so transient cross-thread bursts do not look like slow
clients. Backpressure blocks only the affected producer; if a client remains
slow enough to fill that model-loop buffer, its row is cancelled with
`budget_pressure=client_backpressure` rather than stalling its neighbors.
On process shutdown, admission closes and work drains for
`HIPENGINE_SHUTDOWN_GRACE_SECONDS` (default 5.0) before cooperative cancellation
and long-lived runner close. Ctrl-C and SIGTERM both do this and exit with
status 0. A second Ctrl-C cancels the running requests without waiting for the
grace period; a third ends the process at once. A model that is still loading is
abandoned, not finished. Set `HIPENGINE_MAX_CHAT_SESSIONS` or
`--max-chat-sessions` to cap app-local chat transcript sessions. When a
rejecting admission cap is full, new work fails before enqueue/generation with
HTTP 429 `engine_busy` and `Retry-After: 1`; rejected requests do not allocate
KV/session state. Existing chat sessions may continue when the session cap is
full, and deleting a session frees capacity.

### Tool calling

Interactive `hipengine chat` offers one tool, `bash`. Commands run **on the
client**, with your permissions, in a fresh shell in the directory where you
started chat. The client sends stdout, stderr and exit status to the server.
Use Bash on Linux or macOS, or install Git for Windows for Git Bash. If Bash
is unavailable, chat starts without tools.

At the first command, enter `y` to run it once, `a` to approve all commands
for this chat, or press Enter to deny. `/tools ask` restores confirmation,
`/tools off` disables Bash, and `/tools` shows the current setting. Approval
lasts until you change it or exit, including across `/clear`. Use `--no-tools`
to start without Bash. Piped input or redirected output disables tools unless
`--yes` explicitly approves all commands. Only use `--yes` or `/tools auto`
if you trust the server and the conversation: commands are not sandboxed.

The client allows up to 12 calls per turn, waits up to 60 seconds per command
and returns at most 16 KiB from each output stream. Ctrl-C cancels a running
command. `/retry` continues from recorded tool results rather than replaying
the commands.

`POST /v1/chat/completions` accepts OpenAI-style `tools`, `tool_choice`, and
`parallel_tool_calls` for local-agent clients such as pi. The format on the
model side depends on the checkpoint. [NemoChonk](#nemochonk-on-strix-halo)
uses Mistral v15, not XML. [Hy4 Flash](#hy4-flash-text-inference) uses its own
markers, described [below](#hy4-tool-calls). For Qwen, hipEngine injects a Qwen-style tool
block into the rendered chat prompt and expects the model to emit tool calls as:

```text
<tool_call>
<function=read>
<parameter=path>
README.md
</parameter>
</function>
</tool_call>
```

Legacy `<tool_call>{"name":"read","arguments":{"path":"README.md"}}</tool_call>`
blocks are also accepted by the compatibility parser.

The server converts those blocks to OpenAI-compatible `message.tool_calls` in
non-streaming responses or `delta.tool_calls` chunks in streaming responses, with
`finish_reason: "tool_calls"`. After a tool block parses, repeated Qwen
`<|im_end|>` template terminals are removed only from the outer edges of the
remaining assistant text. If that entire remainder consists only of Qwen
`<|endoftext|>` / `<|im_start|>` / `<|im_end|>` controls, whitespace, and a
marker-bound chat role label, it is discarded as leaked template residue.
Ordinary or interior literal text is preserved, and non-tool outputs are
unchanged. For single-choice streams using the XML host constraint, content and
string-typed argument values stream incrementally; non-string values wait until
the parameter closes so they can be decoded as JSON. The first argument chunk
carries the function name, and all chunks carry the same tool-call id and index.
The server validates the completed call and checks it against the streamed
arguments before emitting `finish_reason: "tool_calls"`. Clients must wait for
that finish event before executing a call. Truncated or invalid live calls end
with an SSE error, never a successful empty response. Legacy JSON compatibility
and other buffered paths split arguments after parsing and validation.
Buffered c>N streams can preserve backend
scheduler chunk telemetry on those argument fragments when the validated
argument string is a contiguous span of the raw tool-call block. Prior assistant
`tool_calls` and `role: "tool"`
messages are also replayed into the prompt as `<tool_call>` and
`<tool_response>` blocks so multi-turn tool loops can continue. Request message
shapes are role-specific: `tool_calls` is accepted only on assistant messages,
and `tool_call_id` is required for tool messages and rejected on non-tool
messages. Incoming assistant `tool_calls`, including restored chat-session
snapshots, must use OpenAI-style function-call objects with non-empty `id` and
`function.name`, `type: "function"`, no unexpected nested keys, and a JSON-string
`function.arguments` value. Tool-call transcripts are matched before prompt
rendering: assistant tool-call ids must be unique in the transcript, and each
`role: "tool"` message must reference a prior unconsumed assistant tool-call id.
After an assistant message with tool calls, subsequent transcript messages must
be `role: "tool"` results until the pending ids are consumed; a transcript may
still end with pending tool calls so clients can send results in the next
session-backed request. The capabilities manifest reports these rules under
`features.tools.transcript_validation`. Consecutive tool results share one
Qwen user turn, with a separate `<tool_response>` block for each result.
Inconsistent request shapes fail before generation: `tool_choice="required"`
or a specific function choice requires at least one `tools` entry, and a
specific function choice must use a valid object shape and name a declared
tool.

Tokenizer encode/decode-backed tool requests combine prompt/rendering, host
processed-logits constraints, and post-generation parsing/validation. If either
capability is unavailable, the strict mask is not installed and the existing
prompt/parse plus fail-closed result validator remains authoritative. In
`tool_choice="auto"`, the XML host constraint admits normal text, including a
preamble before a tool call. Required and specific choices admit only tool
calls. The constraint enforces declared function names and parameter-envelope
structure; values are opaque text until parsing, and full function JSON Schema
semantics remain in the post-generation validator. Parallel calls are allowed
when `parallel_tool_calls` is omitted or `true`; explicit `false` limits output
to at most one call. The closing XML tag is preserved for parsing rather
than registered as a stop sequence; generic outer-tag repair is not used for
XML because it can close an unfinished parameter incorrectly. Unless thinking
is explicitly disabled, the
grammar also accepts one optional `<think>...</think>` prefix before applying
the final text/tool branch, including when no tokenized thinking budget owns the
phase. Once a tool block parses successfully, the
server also rejects multiple parsed calls when `parallel_tool_calls=false` is
explicitly supplied. It does strict result validation when `tool_choice` is
`none`, `required`, or a specific function, when any tool function declares
`"strict": true`, or when `parallel_tool_calls` is explicitly supplied. Strict
validation checks selected tool names, malformed tool-call blocks, and the
declared function `parameters` JSON schema subset. Tool-policy and strict
validation failures return a normal chat response with no successful
`tool_calls`, and
`finish_details.reason` set to `invalid_tool_call`,
`tool_required_not_satisfied`, or `schema_violation`. The coarse
`finish_reason` is usually `"stop"`, but remains `"length"` when the backend
ended because the generation budget was exhausted; in that case
`finish_details` also includes length-limit phase metadata. For
`invalid_tool_call` failures, chat requests may set
`invalid_tool_call_error_mode="hard_error"` to receive an HTTP error in
non-streaming responses or an SSE `error` chunk in streaming responses. The
default remains the normal chat response described above on buffered and
non-streaming paths. Live XML streams always surface final validation failures
as SSE errors, because argument fragments may already have reached the client.
For buffered c>N streams that have backend scheduler chunks, final done choices
also include private `choices[].hipengine.withheld_scheduler_tool_chunks`
diagnostics when those chunks were withheld because the parsed tool call was
invalid or the raw argument span could not be mapped safely; the payload never
contains raw `<tool_call>` text or raw arguments.
For logprob requests, unmappable scheduler logprob chunks similarly produce
private `choices[].hipengine.withheld_scheduler_logprob_chunks` diagnostics with
counts and hashes, without raw reasoning or answer text.
`/v1/hipengine/capabilities` reports these normal-response failure reasons under
`features.tools.result_validation_failure_reasons`. Compatibility parsing
recovers a common duplicated-start form,
`<tool_call><tool_call>{...}</tool_call>`, when the inner JSON is otherwise a
valid tool call, and removes an otherwise-empty outer Qwen template-control
residue after a valid call. It also removes an unfinished canonical
`<tool_call>{"name":"...","arguments":` duplicate prefix before a later valid
call for the same tool only when the remaining text contains at most one
unmatched argument-object opener followed entirely by recognized Qwen controls
and role labels. Ordinary or mismatched content is preserved. The manifest
reports these repairs under `features.tools.compatibility_parser_repairs`.
Tool-enabled requests fail closed
on unparseable `<tool_call>` markup, reported as
`features.tools.malformed_json_compatibility =
"invalid_tool_call_when_tools_enabled"`. Strict validation uses the same
duplicated-start repair before schema checks, but still rejects truly malformed
tool-call blocks as reported by `features.tools.strict_malformed_blocks_rejected`.
When `tool_choice="none"` and tokenization is available, the sampler suppresses
the first token of the Qwen `<tool_call>` start marker. When
`tool_choice="required"` or a specific function is requested and tokenization is
available, the sampler forces a tool prefix before ordinary token selection.
Specific function choices, plus `required` mode with exactly one function tool,
atomically queue the independently tokenized
`<tool_call>\n<function=NAME>\n` header from its first token. Parameter names and
values remain model-generated; strict schemas do not extend the forced prefix.
Multi-tool `required` mode queues only `<tool_call>` and leaves tool-name
selection to the model. If a tokenized thinking budget is active, the applicable
whole prefix is held until the `</think>` close sequence has moved the row into
answer phase.

The XML structural constraint can queue a deterministic closing suffix at a
parameter boundary, including `</function>\n</tool_call>`, only when its tokenized
length exactly matches the remaining budget. It does not invent or close an
unfinished parameter value, and it preserves the outer closing tag for parsing
rather than stopping on it. Every forced token is revalidated against the
grammar; token decode failures, empty token text, and an empty constrained
candidate set fail closed. Tool constraints block
native GPU sampling and raw-target MTP. They use host processed logits, and can
use MTP when the model plugin implements processed acceptance for the request's
constraint contract. This is not native-sampler parity. Full JSON Schema argument
constraints remain post-generation.

The current post-generation schema subset covers `type`, `enum`, `const`,
local references with `$ref` into `$defs` or `definitions`, schema composition
with `allOf` / `anyOf` / `oneOf` / `not`, conditionals with `if` / `then` /
`else`, object `properties` / `patternProperties` / `propertyNames` /
`required` / `dependentRequired` / `dependentSchemas` /
`additionalProperties: false` or a schema / `minProperties` / `maxProperties`,
array `items` / `contains` with `minItems` / `maxItems` / `minContains` /
`maxContains`, `uniqueItems`, string `minLength` / `maxLength` / `pattern`,
and numeric `minimum` / `maximum` /
`exclusiveMinimum` / `exclusiveMaximum` / `multipleOf`. `enum`, `const`, and
array `uniqueItems` use JSON-typed value equality after generation, so booleans
are distinct from numbers while numeric `1` and `1.0` compare equal. String
`pattern` and object
`patternProperties` use Python regular-expression search semantics after
generation, and invalid regexes are rejected before generation. Numeric
`multipleOf` uses decimal divisibility semantics after generation, and
non-positive or non-finite divisors are rejected before generation. Unsupported
validation keywords are rejected before generation when strict tool validation
would use the schema; remote, unresolved, non-object, or cyclic `$ref` targets
are rejected before generation too. Annotation keys such as `title`,
`description`, `default`, and `format` are
accepted but ignored by validation. Apart from canonical envelope/name/root-
object syntax and the selected strict-schema first-string-key anchor described
above, schema semantics are result validation only; full decode-time JSON Schema
grammars remain unsupported.

#### Hy4 tool calls

Hy4 writes calls between its own single-token markers
(`<tool_calls:opensource>`, `<tool_call:opensource>`, `<arg_key:opensource>`,
`<arg_value:opensource>`). The embedded chat template renders the tools and the
tool history. The XML rules above (host constraint, forced prefix, repairs) do
not apply; an output grammar enforces the call instead:

- **`tool_choice`:** `auto` admits text, a call, or text followed by calls.
  `required` admits only calls, after reasoning if it is on. A named function
  admits exactly one call to it. `none` suppresses the call marker.
- **Parallel calls:** allowed unless `parallel_tool_calls` is `false`.
- **Arguments:** declared names, required parameters, integers, booleans,
  arrays, objects and string enums are enforced. Strings are written without
  quotes or escapes and returned verbatim.
- **Order:** each declared argument is admitted once, in any order. This holds
  for every model with an output grammar for tools (Hy4, NemoChonk, Qwen4Exp,
  Inkling 2), and for members of nested objects. An undeclared argument needs
  `additionalProperties` in the tool's schema.
- **Not enforced while decoding:** string `format`, string-or-other unions, and
  schemas with top-level combinators or undeclared required keys. The function
  name and call framing still are, and strict requests validate the arguments
  afterwards.
- **Union arguments:** for a string-or-null parameter, the bare text `null` is
  read as JSON null.
- **Streaming:** a request with tools is buffered and its calls are sent once
  the turn is complete.

### Structured outputs

Completion and chat requests accept `response_format: {"type": "json_object"}`,
`{"type": "json_schema", "json_schema": {"schema": ...}}`, or
`{"type": "text"}`. JSON-object and JSON-schema modes add prompt hints and
validate the completed visible output after generation. JSON-object mode, plus
JSON Schema / guided-JSON schemas with an object root, also masks host-sampler
candidates to strict root-object JSON prefixes on tokenizer encode/decode-backed
PARO/GGUF rows. When the remaining decode budget exactly fits a tokenizer-
lowered suffix that makes the current prefix parse as a valid JSON root object,
the suffix is
queued as forced tokens and still goes through normal model decode/KV updates.
This covers syntax masking, parse-validated brace/bracket closes, and
value-string quote repair; unsafe missing values are not fabricated. This is
strict root-object syntax, not full JSON Schema-constrained decoding.
Valid JSON is returned normally; invalid stop-finished outputs return a normal
response with empty successful content and
`finish_details.reason: "schema_violation"`. Length finishes keep their visible
partial text. Structurally repairable partial root-object JSON prefixes can
produce deterministic continuation handles; prefixes that are already
structurally invalid, such as mismatched close delimiters, report
`finish_details.reason: "schema_violation"` and `continuation_eligible: false`
while keeping coarse `finish_reason: "length"`. This applies to JSON-object
mode and JSON Schema/guided-JSON schema requests when the partial output has
begun with `{`. The capabilities manifest reports this normal-response failure
reason under
`features.structured_outputs.result_validation_failure_reasons`.
`features.structured_outputs.length_finish_structural_validation` is
`"root_object_json_prefix"` when this structural length-finish guard is active.
`features.structured_outputs.decode_time_close_forcing` reports
`"host_json_object_parse_validated_suffix"` for the host close-forcing path.

JSON-schema result validation uses the same supported subset as strict tool
argument validation: `type`, `enum`, `const`, object `properties` /
`patternProperties` / `propertyNames` / `required` / `dependentRequired` /
`dependentSchemas` / `additionalProperties: false` or a supported subschema /
`minProperties` / `maxProperties`, array `items` / `contains` / `minItems` /
`maxItems` / `minContains` / `maxContains` / `uniqueItems`, string `minLength`
/ `maxLength` / `pattern`, numeric min/max / `multipleOf` bounds, and schema
composition with `allOf` / `anyOf` / `oneOf` / `not`, plus conditionals with
`if` / `then` / `else` and local `$ref` into `$defs` / `definitions`.
Unsupported validation keywords are rejected before generation instead of being
silently ignored;
annotation keys, including `format`, are accepted but ignored by validation.
This is result validation plus root-object syntax masking/close forcing, not
full JSON Schema-constrained decoding.

`guided_json` uses the same JSON result paths and object-root close-forcing
behavior as `response_format`. It accepts `true` for JSON-object validation, a
JSON Schema object, a
`{"schema": ...}` wrapper, or a string containing a JSON Schema object. It uses
the same prompt hints, schema subset, buffered streaming behavior, length-finish
continuation behavior, JSON-object structural invalidation, and
`schema_violation` failure reason as `response_format`.

Regex guidance is also result-validation only. `guided_regex` accepts a
non-empty Python regular-expression string. Chat requests add a prompt hint that
asks the model to fully match the expression. Stop-finished visible output is
accepted when `re.fullmatch()` succeeds after surrounding whitespace is
stripped; invalid regex syntax is rejected before generation, and invalid
stop-finished outputs return empty successful content with
`finish_details.reason: "schema_violation"`. Length-finished partial regex
outputs keep their partial text and can produce a continuation handle in
deterministic buffered mode.

Choice guidance is also result-validation only. `guided_choice` accepts a
non-empty array of non-empty strings. Chat requests add a prompt hint that asks
for exactly one listed choice. Stop-finished visible output is accepted when it
matches one listed choice after surrounding whitespace is stripped; invalid
stop-finished outputs return empty successful content with
`finish_details.reason: "schema_violation"`. Length-finished partial choice
outputs keep their partial text and can produce a continuation handle in
deterministic buffered mode.

Patch/diff guidance is also result-validation only. `guided_patch` and
`guided_diff` accept `true`, `"unified_diff"`, or an object such as
`{"type":"unified_diff"}` / `{"format":"unified_diff","fenced":"optional"}`.
The default `fenced:"optional"` accepts raw unified diffs or one fenced
`diff` / `patch` block; `fenced:true` / `"required"` requires the fenced block,
and `fenced:false` / `"forbidden"` requires raw unified diff text. Chat requests
add a prompt hint that asks for a raw unified diff or one fenced block.
Stop-finished outputs that do not satisfy the selected policy return empty
successful content and `finish_details.reason: "schema_violation"`;
length-finished partial patches keep their partial text and can produce a
continuation handle in deterministic buffered mode. The capabilities manifest
reports the supported unified-diff format, accepted fence labels, allowed
`fenced` policies, and default policy under `features.structured_outputs`.

User-supplied and full schema grammar decoding is not currently supported. The
capabilities manifest reports built-in root-object syntax under
`features.structured_outputs.strict_decoding_scope`, while
`features.grammars.enabled=false` lists true user-supplied grammar fields such as
`grammar`, `guided_grammar`, and `guided_decoding_backend` as unsupported.
Those fields reject before generation with matched routing metadata;
`guided_json` schema semantics, regex, choice, patch, and diff remain listed
under `features.grammars.result_validation_only`.

### Thinking / no-think controls

Chat requests accept the model-native reasoning controls and optional
engine-level thinking budgets. The complete request contract, resolution rules,
error rules, and per-model matrix live in
[Reasoning controls](reference/REASONING-CONTROLS.md).

- `reasoning_effort` accepts the standard levels `minimal`, `low`, `medium`,
  `high`, `xhigh`, and `max`, plus off aliases `none`, `off`, `disabled`,
  `disable`, `0`, `false`, `nothink`, and `no_think`. The server resolves the
  request against the loaded model's native scale (nearest native level, upward
  on a tie) or returns HTTP 400 naming the submitted field and supported
  values. Unknown names are rejected.
- With no control, the model template's own default applies. `enable_thinking`
  and `chat_template_kwargs.enable_thinking` are tri-state; omission is
  preserved. Off exists only where the model has it: Muse Glimmer 1.5/1.0 and
  NemoChonk return 400 for off; Gemma 4, Laguna, Qwen, Hy4, and Inkling 2 map
  off to their native template control. Muse Glimmer 1.5 also accepts
  `chat_template_kwargs.reasoning_strength` and numeric strength strings.
- Conflicting controls (for example `enable_thinking=false` with
  `reasoning_effort=low`, two nested fields that disagree, two different values
  for one budget such as `hard_think_cap` and `reasoning.budget_tokens`, or an
  explicit off with a budget field) return HTTP 400 naming both fields.
  Equivalent controls are accepted. A budget field on a model whose template
  defaults to off opens reasoning. See
  [`reference/REASONING-CONTROLS.md`](reference/REASONING-CONTROLS.md).
- Effort-derived token-budget defaults are applied only when the served
  generator declares `supports_thinking_budget=true`; explicit budget fields on
  other models return a parameter-specific 400 before sampling. Defaults are
  clamped to request `max_tokens`, the configured bounded chat default, and
  remaining admitted context when tokenizer/context metadata is available.
- When a standard name was rounded or collapsed, the response reports
  `hipengine.reasoning_controls` with `requested_effort`, `resolved_level`, and
  `rounded`. Responses with reasoning report
  `usage.completion_tokens_details.reasoning_tokens` (and
  `usage.reasoning_tokens`). `GET /v1/hipengine/capabilities` publishes the
  loaded model's native levels, resolution map, off support, default, budget
  support, and system-override rule under
  `features.reasoning_controls.model`.
- `chat_template_kwargs.reasoning_effort` maps to the same resolution and soft
  effort controls as the top-level field.
- Numeric budget aliases are accepted and normalized:
  `thinking_token_budget`, `chat_template_kwargs.thinking_budget`, and
  `thinking.budget_tokens` / `thinking.max_tokens` map to the effective hard
  thinking cap.
- Explicit control fields are accepted on chat requests:
  `max_think_tokens`, `min_answer_tokens`, `hard_think_cap`,
  `soft_close_window`, `hard_close_message`, and `hard_close_sequence`.
  `max_think_tokens` supplies the hard cap when no separate hard cap is set;
  with an explicit hard cap it remains a soft prompt target. The hard cap,
  the soft window and a default answer reserve are clamped to the effective
  generation budget; a `min_answer_tokens` named in the request is kept in full
  or refused. Tokenizer-backed
  lowering also subtracts the complete close sequence and the admitted answer
  reserve before deciding the enforced cap. `min_answer_tokens` reserves room
  rather than requiring the model to emit that many answer tokens before EOS.
  A positive reserve alone activates close control. If the close sequence plus
  reserve cannot fit, admission fails before generation (an error event for an
  SSE response whose headers have already been sent).
- Nested `thinking` or `reasoning` objects with `type`, `enabled`, or `effort`
  are accepted for OpenAI-compatible proxy variants; nested `thinking` and
  `reasoning` also accept the budget fields above plus `allow_unbounded`.
- `thinking.allow_unbounded=true` or `reasoning.allow_unbounded=true` disables
  the effort-derived default hard thinking cap when the request does not also
  set an explicit hard cap. Explicit `thinking.max_tokens`,
  `reasoning.max_tokens`, `*.budget_tokens`, `*.hard_think_cap`, top-level
  `thinking_token_budget`, or top-level `hard_think_cap` still set a hard cap
  and are enforced as usual. An answer reserve still limits reasoning to leave
  space for closing and answer tokens; set `min_answer_tokens=0` to disable
  that reserve too.

Budget fields are prompt hints plus host-sampler thinking-budget policy today. The
server validates that any `hard_close_sequence` contains the parser-recognized
`</think>` marker. When the served engine exposes tokenization and an effective
`hard_think_cap` is present, chat generation lowers `hard_close_sequence` or the
default `</think>` marker into token ids, applies a host-sampler sparse
soft-close bias ramp to the first close token inside the soft window, suppresses
EOS while the row is still in reasoning/closing phase when an EOS token id is
available, and forces the full close sequence at the hard cap on host-sampled
PARO/GGUF paths. Flash-Next direct and scheduler-owned AR use the same
request-owned thinking state; closing tokens pass through ordinary model
updates, and finish metadata reports the state and counts. The reasoning count
includes generated closing tokens, and `usage.reasoning_tokens` reports that
same count; only a choice whose engine reported none is estimated from its
parsed reasoning text. **MTP + thinking** describes which budgets a speculative
request keeps. Qwen PARO/GGUF host-sampled paths resolve tokenizer EOS into
the sampler when the request does not supply `eos_token_id`. If a soft-biased
first close token is selected, the remaining close suffix is forced through
normal token selection so KV state remains consistent. If tokenization is
unavailable, generation remains prompt-hint-only rather than failing. Native GPU
sampler parity is separate from the model-specific MTP control support described
under **MTP + thinking**. Generic
sampler `min_tokens` / `eos_token_id` still suppresses EOS for ordinary
generation independent of thinking-budget phase policy. Chat `count_tokens`
diagnostics honor app-local `session.id` transcript prefixes exactly as stored.
Chat `fit_context` and generation use the same prefix policy. With
`session.context_overflow_policy="new_session"`, a stored transcript prefix is
dropped only when prefix+request overflows and the current request alone fits.
With `session.context_overflow_policy="truncate_oldest_visible"`, the server
searches for the shortest dropped oldest prefix whose retained suffix still
renders as a valid tool transcript and fits.
Both diagnostics lower the configured close sequence into token ids and return
an initial thinking-budget state plus `allow_unbounded=true` when that merged
control is active for harness/debug verification when tokenization is available.
The capabilities manifest exposes enforcement under
`features.reasoning_controls.token_budget_enforced`,
`hard_close_token_forcing`, `soft_close_bias`, `eos_suppression`,
`diagnostic_close_token_lowering`, and `diagnostic_initial_state`.

For pi, prefer `compat.thinkingFormat: "qwen"` with `reasoning: true` if you want
pi's thinking toggle to send `enable_thinking`; keep `supportsReasoningEffort`
set to `false` if you only want the Qwen flag and not OpenAI
`reasoning_effort`, and keep `supportsUsageInStreaming` set to `true` so pi can
request usage metadata on SSE responses. A minimal pi `models.json` example is
checked in at `docs/examples/pi-agent/models.json`. Keep its `contextWindow`
aligned with the server's effective `/v1/hipengine/capabilities` context; the
checked-in value is a conservative W7900 example, not a model-family guarantee.
If pi reports `Current model does not support thinking` for a Qwen endpoint,
check the selected `models.json` entry first: `reasoning` must be `true` and
`compat.thinkingFormat` must be `"qwen"`. Setting `reasoning:false` disables
pi's thinking UI even when the server supports Qwen `enable_thinking`.

Validate the pi snippet, including the fields that keep pi's thinking UI
enabled, with:

```bash
python3 scripts/validate_pi_agent_models.py \
  --config docs/examples/pi-agent/models.json
```

Validate the same snippet against a running server capability manifest, and
optionally POST small Qwen tool-call, streaming tool-call, and thinking smoke
requests, with:

```bash
python3 scripts/validate_pi_agent_models.py \
  --config docs/examples/pi-agent/models.json \
  --base-url http://127.0.0.1:8000/v1 \
  --chat-smoke \
  --streaming-smoke \
  --reasoning-smoke
```

The `--chat-smoke` check requires the response to finish with a parsed
`record_result` tool call whose OpenAI envelope has `id`, `type: "function"`,
and `function.name` / JSON-string `function.arguments` only, with arguments
that set `result` to `"ok"`. Ordinary assistant text, raw `<tool_call>` markup,
a missing or malformed `tool_calls` payload, raw `<tool_call>` leakage in
assistant `content` or `reasoning_content` alongside parsed tool calls, or the
wrong tool argument fails validation. The `--streaming-smoke` check sends the
same tool request as `stream=true` with `stream_options.include_usage=true`,
requires the first `delta.tool_calls[]` fragment for a call to carry a valid
OpenAI `id` / `type` / `function.name` envelope, reconstructs streamed argument
fragments, rejects raw `<tool_call>` leakage, and requires both a usage SSE
payload and final `data: [DONE]`. The
`--reasoning-smoke` check sends `enable_thinking=true`, requires a non-empty
parsed `message.reasoning_content`, and fails if raw `<think>` markup leaks into
assistant text fields.

### Jouzu model catalog

`GET /v1/jouzu/model-catalog` publishes a Jouzu model-catalog v1 snapshot for
the model currently loaded by this server. It uses the same bearer authentication
as the other API endpoints and returns
`application/vnd.jouzu.model-catalog+json; version=1`. The offering is derived
from `/v1/hipengine/capabilities`, including the effective context, input
modalities, tools, and reasoning levels; it does not use a model-name allowlist.
`maxOutputTokens` equals the context window, because the server has no lower
output ceiling: `--chat-default-max-tokens` only applies to requests that omit a
limit. Jouzu trims the value to the room each prompt leaves. A model that declares
no reasoning controls is published as non-reasoning, and an on/off model defaults
to `high`, the budget the server gives a plain "on". Images are advertised only
when the model accepts them in streamed requests with tools.

`catalogId` is derived from the server's hostname and port, so several hipEngine
servers can be Jouzu sources at once. It survives restarts, but changes if the
hostname or port does; run containers with a fixed `--hostname`.

With [several models](#several-models) the snapshot offers each one, including
unloaded models, which load on request. A model that has not loaded since it was
listed cannot be described yet and is left out; `extensions.hipengine.withheld`
says why. Refresh the Jouzu catalog after `hipengine add` or `remove`.

To let Jouzu create a route without a local `models.json` provider entry, add a
custom catalog source with:

- URL `http://127.0.0.1:8000/v1/jouzu/model-catalog` (or the corresponding
  host and port).
- Bearer authentication using the same API key configured on hipEngine. For
  example, start hipEngine with `--api-key "$HIPENGINE_API_KEY"` and make that
  variable available to Jouzu as well.
- The source URL must end in `/v1/jouzu/model-catalog`; Jouzu uses that route to
  derive the OpenAI-compatible `/v1` inference base URL.

The published document declares `source.type: "authenticated_gateway"`, so
Jouzu requires bearer authentication for this gateway route. An unauthenticated
source is treated as an ordinary metadata catalog and can only update a provider
that is already configured in `models.json`.

After adding or changing the source, refresh it from Settings / Catalogs or with
`Ctrl+Shift+R` in the Models view. The catalog contains one offering for the
currently loaded text model. Models that declare only a non-text generation
surface are not advertised as chat-completions models. With `--no-eager-load`,
the catalog contains no offering until the model is loaded; this avoids guessing
its modalities or reasoning levels from lazy-startup fallbacks. When the
offering is withheld (lazy, not ready, non-text surface, or unknown context), the
snapshot declares `scope.complete: false` so Jouzu retires a previously active
offering instead of quarantining an empty complete catalog. Each emitted
snapshot has a unique `revision` and a monotonically advancing `sequence`, so a
loaded → withheld → loaded transition never reuses a revision with different
content.

### Local-agent config validation

A minimal OpenAI-compatible local-agent config is checked in at
`docs/examples/local-agent/openai-compatible.json`. It discovers the served
model id from `/v1/hipengine/capabilities`, uses deterministic Qwen-friendly
defaults (`temperature=0`, `reasoning_effort=none`), enables SSE usage and
hipEngine extension metadata, sets `timeout_ms`, sends tool schemas per request,
explicitly sends `session.commit="append_none"` as the current stateless
no-retain policy, and keeps stateful `session.id` out of the default payload
plus intentionally unused tool-policy fields and unsupported
grammar/guidance fields in `do_not_send`. Validation-only controls such as
`guided_json`, `guided_regex`, `guided_choice`, `guided_patch`, and
`guided_diff` are not blocklisted.

When `--chat-smoke` is used and the config enables tools, the validator sends a
specific `record_result` tool choice and requires the server response to contain
that parsed tool call with JSON arguments that set `result` to `"ok"`. If tools
are disabled, the smoke only requires a valid chat completion response. Raw
`<tool_call>` markup in assistant `content` or `reasoning_content` is treated
as a failed adapter contract, even if a parsed `tool_calls` payload is also
present.

Known agent fields that are advertised as unsupported are rejected before
generation work starts. Stateless requests without a `session` object default
to no generated-tail retention, and `session.commit="append_none"` is accepted
as an explicit no-retain marker. Buffered non-streaming chat requests may set
`session.id`. With a session id, the default commit is `append_visible_only`;
`append_none`, `append_prompt_only`, and explicit debug `append_all` are also
accepted. The server stores an app-local visible transcript, strips parsed
`reasoning_content` from visible-only assistant commits, and reports the
effective `finish_details.cache_action`. This is transcript replay, not
resident-KV visible re-prefill: `/v1/hipengine/capabilities` reports
`sessions.commit_policy.resident_kv_commit=false`,
`sessions.commit_policy.visible_only_reprefill=false`, and
`sessions.commit_policy.visible_only_replay="rerender_app_local_transcript"`.
Stateful buffered chat requests may also set `session.context_overflow_policy`.
The default policy is `reject` (`fail` is accepted as an alias). Under
`new_session`, generation and `/v1/hipengine/fit_context` first render the
stored prefix plus request; when that overflows but the current request alone
fits, the request is generated without the stored prefix and the app-local
transcript is replaced on successful commit. Under `truncate_oldest_visible`,
the server drops oldest stored transcript messages until the retained suffix
plus current request both renders as a valid tool transcript and fits, then
replaces the stored transcript with that suffix on successful commit. The
response/error fit metadata reports `clear_policy`, `would_reset_session`,
`would_truncate`, sanitized `would_drop` entries for dropped `session_prefix`
segments, and `kept_segments`; request messages are never dropped by either
policy. Transient auto-clear, summary compaction, and pinned-prefix policies are
not implemented.
Deterministic buffered chat session requests that stop by generation length may
mint continuation handles; the resume request must send the same existing
`session.id` and omit `messages`.
Streamed turns are stored like buffered ones, before the final event.
This is not resident KV reuse. `session.id` on completions,
`n>1`, unsupported `session.commit` modes, and other `session` payloads return
HTTP 400 with `error.code: "unsupported_parameter"` and `error.param` set to the
rejected field.
`continuation_id` is intentionally kept in the example config's
`do_not_send` list so local agents do not invent handles; a handle returned by
the server can be sent back on the supported resume path described above.

Authenticated `GET /v1/hipengine/sessions` returns metadata only: active session
count, storage type, `resident_state_reuse=false`, per-session id/message-count
timestamps, configured `max_active` cap, pending creation count, and active
continuation-handle count. It does not return transcript, prompt, generated, or
tool-result text. `DELETE /v1/hipengine/sessions/{session_id}` removes one
app-local transcript session and returns `deleted: true` or `false`.

Authenticated `POST /v1/hipengine/sessions/{session_id}/fork` with body
`{"id":"new_session_id"}` clones the source app-local transcript into the target
session id. The fork preserves visible transcript messages as of the request and
then the two sessions diverge independently on later commits. Nested
JSON-compatible transcript data, including assistant `tool_calls`, is copied so
branches do not share mutable tool-call objects. It rejects missing source
sessions, empty or existing target ids, same-id forks, and configured
chat-session cap overflow. Cap rejections use `engine_busy`, `Retry-After`, and
matched `error.hipengine.routing` metadata with
`overload_source: "chat_session_cap"`. Forks are transcript-only:
`resident_state_reuse=false`, no resident KV state is copied.
The capabilities manifest reports this under
`sessions.metadata.transcript_message_copy="json_deep_copy"` and
`sessions.metadata.fork_deep_copies_transcript=true`.

Authenticated `POST /v1/hipengine/sessions/{session_id}/rollback` with body
`{"message_count":2}` trims the app-local visible transcript to exactly that
message count. It rejects missing source sessions and counts larger than the
current transcript. Responses include previous and retained message counts but
do not include transcript content. Rollbacks are transcript-only:
`resident_state_reuse=false`, no resident KV state is rewound. Retained
messages are copied before the rollback record is installed, so nested tool-call
state from the pre-rollback record is not shared.
The capabilities manifest advertises this with
`sessions.metadata.rollback_deep_copies_retained_transcript=true`.

Authenticated `GET /v1/hipengine/sessions/{session_id}/snapshot` exports a
versioned `hipengine.chat_session_snapshot.v1` snapshot for that app-local
transcript session. Unlike the metadata list, this response intentionally
includes the visible transcript messages so a client can save it. The snapshot
records served model id, backend, quant, tokenizer compatibility metadata,
storage, timestamps, and `resident_state_reuse=false`; it does not include
resident KV, tokenizer state, or decode/sampling state. Exported transcript
messages are deep copies of the app-local session messages. Authenticated
`POST /v1/hipengine/sessions/{session_id}/snapshot` restores the snapshot into
the same session id after validating schema, model id, backend, quant, storage,
tokenizer metadata when the model is loaded, message shape, text content parts,
supported roles (`system`, `developer`, `user`, `assistant`, `tool`), message
string metadata, role-specific `tool_calls` / `tool_call_id` placement, nested
assistant `tool_calls` objects, unique assistant tool-call ids, tool-result
references to prior unconsumed tool-call ids, required tool-result ordering
before the next non-tool message, and valid JSON `function.arguments` strings.
Incompatible or corrupted snapshots fail before
creating the session. Restoring a new session is subject to the configured
chat-session cap; when the cap is full, the server returns `engine_busy` without
creating partial session state and includes matched `error.hipengine.routing`
metadata with `overload_source: "chat_session_cap"`.
Snapshot export copy behavior is advertised as
`sessions.metadata.snapshot_export_deep_copies_transcript=true`.

Validate the config against a running server with:

```bash
python3 scripts/validate_local_agent_config.py \
  --config docs/examples/local-agent/openai-compatible.json \
  --base-url http://127.0.0.1:8000/v1
```

If `HIPENGINE_API_KEY` is set, the validator uses it automatically. Add
`--chat-smoke` to POST a small non-streaming chat request with the documented
tool schema shape and verify that the generated request does not include fields
listed in `do_not_send`.

### Error taxonomy

All JSON error responses use OpenAI-style `{"error": ...}` payloads with
`message`, `type`, `code`, and `param`. hipEngine also adds
`error.hipengine` when the error has a stable machine code. That extension
contains the canonical AGENTIC code, HTTP status, retryability, and
`legacy_code` when the OpenAI-facing `error.code` is kept for compatibility.
Streaming failures use the same error object inside the final SSE error chunk.
Request-body validation failures set `error.param` to the first field path
reported by FastAPI/Pydantic when available, for example `prompt` or
`messages.0.content`.

Clients should handle these canonical codes from `error.hipengine.code` on
error payloads. The same manifest also advertises `invalid_tool_call` because
parsed tool-policy checks and strict tool result validation emit it as a normal
chat `finish_details.reason` by default and as an opt-in hard-error payload
when `invalid_tool_call_error_mode="hard_error"`.

| Code | Status | Retry | Current emission |
| --- | ---: | --- | --- |
| `unsupported_parameter` | 400 | no | Unsupported request field/value. Legacy `error.code` can be `unsupported_content_type` for non-text chat content parts. |
| `unsupported_feature` | 501 | no | Requested optional runtime feature is unavailable for the served model, for example tokenizer/counting diagnostics without tokenizer hooks. |
| `invalid_tool_call` | 400 | no | Normal chat `finish_details.reason` for parsed undeclared tool names, multi-call output with `parallel_tool_calls=false`, strict tool result-validation failures, and unparseable `<tool_call>` markup in tool-enabled requests; opt-in HTTP/SSE hard-error payload when `invalid_tool_call_error_mode="hard_error"`, or an SSE error by default for live XML streams. Compatibility parsing recovers a duplicated `<tool_call>` start marker only when the wrapped inner JSON is valid. |
| `schema_violation` | 422 | no | Request body or server-side request validation errors; also normal `finish_details.reason` for invalid `response_format` or strict tool schema results. Legacy `error.code` is `validation_error` or `invalid_request`. |
| `invalid_continuation` | 400 | no | Unknown, consumed, wrong-endpoint, wrong-model, or otherwise incompatible `continuation_id`. |
| `continuation_expired` | 410 | no | Known `continuation_id` that expired before resume. |
| `context_overflow` | 400 | no | Prompt plus `max_tokens` exceeds admitted context; legacy `error.code` is `context_length_exceeded`; payload includes `error.fit_context` with max allowed/recommended `max_tokens`, overflow tokens, clear/reset policy metadata, and matched-route diagnostics under `error.hipengine.routing`. |
| `deadline_exceeded` | 408 | yes | `timeout_ms` or server default deadline expired. |
| `cancelled` | 499 | yes | Client disconnect/cancel observed at server await or stream boundaries. |
| `engine_busy` | 429 | yes | Generation queue or chat-session cap rejected the request before generation; matched request routes include `error.hipengine.routing` with an `overload_source`. |
| `engine_unavailable` | 503 | yes | The resident engine did not answer a command within its liveness budget and may recover. `error.message` names the method, the budget, and the activity that held the driver thread. |
| `engine_closed` | 503 | no | The resident engine closed after a fatal failure. `error.message` names the cause and `/ready` reports `unhealthy`. Restart the server to restore serving. |
| `speculation_unavailable` | 503 | no | Speculation requested by name is switched off until the server restarts. Send the request without it. |
| `startup_failed` | 503 | no | A startup check failed after readiness. See `/ready`, then restart the server. |
| `resident_prepare_failed` | 503 | no | The configured context, slot count or KV policy cannot be prepared. The message names the setting to change. |
| `capabilities_unavailable` | 503 | no | The capability report hit an unexpected fault. |
| `generation_failed` | 500 | no | Generation failed for a reason the server does not recognise. |
| `bad_generator_output` | 500 | no | The engine returned a different number of outputs than prompts. |
| `invalid_api_key` | 401 | no | The API key is missing or wrong. |
| `invalid_eval_request` | 400 | no | An evaluation request is malformed. |
| `invalid_kv_policy` | 400 | no | A KV policy field is malformed. |
| `unsupported_kv_policy` | 400 | no | The requested KV policy does not match what this server runs. |
| `tool_required_not_satisfied` | 400 | no | The model made no tool call although the request required one. Normal chat `finish_details.reason`, or an opt-in hard error. |
| `insufficient_memory` | 503 | yes | The request does not fit free device memory now and was refused before anything was allocated. The engine keeps serving. |
| `internal_error` | 500 | no | An unexpected server fault escaped request handling. The payload still carries `error.message`, `error.code`, and `error.hipengine.exception_type`, so a client never receives a bodyless or non-JSON 500; the traceback stays in the server log. |
| `execution_failed` | 500 | yes | The request's own execution step failed before its result could be applied, so the engine contained the failure and kept serving; `error.hipengine.execution` names the phase, the affected `request_ids`, the `work_kind`, and whether the failed step may have mutated device state (`state_mutation`). A fatal failure that closes the resident service is reported separately: `/ready` turns `unhealthy` and in-flight requests fail with `engine_closed`. |
| `model_unavailable` | 404 | no | Requested model is not served; legacy `error.code` is `model_not_found`; `error.hipengine.routing` describes the failed single-model match. |
| `model_load_failed` | 503 | no | The model is listed but its last load failed. Fix the cause and run `hipengine load`. |
| `model_not_loaded` | 503 | no | The request reads state from a model that is not loaded. Only a POST request loads a model. |
| `routing_failed` | 502 | yes | The process serving the model stopped before it finished the request. The next request loads the model again. |

The same table is advertised programmatically under
`/v1/hipengine/capabilities` as `errors`.

Retry means that the same request, sent again unchanged to this server, could
succeed without anyone stepping in. HTTP error responses repeat it as
`x-should-retry: true` or `false`, which OpenAI SDKs obey; without it they retry
every 5xx. Retryable 429 and 503 responses also carry `Retry-After`. Back off
with jitter and give up after two or three attempts. Retry `deadline_exceeded`
at most once, because a request that is too long for its timeout expires again.

A stream that has started already sent HTTP 200, so its error event carries only
`error.hipengine.retryable`. Retry it only if the partial text can be discarded.

### Health and readiness

`GET /health` is a liveness probe. It returns only `status=ok` plus the served
model id and should not be used to infer that eager warmup has completed.

`GET /ready` is the readiness probe for local harnesses and process managers. It
returns HTTP 200 with `ready=true` when startup is ready and the loaded engine
service can accept work. It returns HTTP 503 with `ready=false` when either
condition fails. Readiness is published after the required stages (engine
creation, resident preparation, raw warmup, scratch probe, the optional
free-memory guard, and ready-file publication). The bounded chat smoke and the
speculative MTP smoke run after readiness: their `startup.checks` entries start
as `pending`, update to `passed` or `failed` when finished, and fill
`startup.last_timings_s.chat_smoke_s` / `mtp_smoke_s`; `startup_total_s` is the
time to readiness, not the time those background checks finish. While a
deferred smoke is pending, `/ready` answers from static metric defaults instead
of queueing its live-loop probe behind the busy driver. A failed deferred chat
smoke, or an MTP smoke that closes the engine service, records `startup.error`
and makes `/ready` return 503 (and removes the ready file); a healthy-engine MTP
smoke failure remains a recorded `failed` check because the AR fallback still
serves. The payload includes non-sensitive
diagnostics for model loaded state, eager warmup completion, last startup timing,
configured/effective context, KV policy/capacity estimate, artifact SHA-256 and
artifact/backend/target/quant/layout/scale capability decision when approximate
KV was requested, requested/effective storage, diagnostic-override and promotion
eligibility, KV pool counters,
graph cache counters, selected backend/device environment, parsed visible GPU
list plus selected visible device from `HIP_VISIBLE_DEVICES` /
`ROCR_VISIBLE_DEVICES`, generation queue depth/max-depth, active worker state,
active backend request count/configured cap, app-local session counts, stored
message counts, configured chat-session cap, pending session creations, and
continuation-handle counts. It intentionally omits prompts, generated text,
tool results, and raw
request/response payloads.
Generation requests that arrive while the deferred smoke runs wait for it to
finish. They would otherwise share decode batches with its prompts, and the first
greedy answer after a cold start would differ from later ones.

Readiness does not run a full-context capacity test:
`context.capacity_verified_by_readiness` is false. Configured/effective context,
a startup scratch probe, and a successful short request do not establish that a
full-depth prompt plus its output allowance fits.

If eager startup fails, the server does not stay up unready. The failed stage,
exception type, generic message, and operator guidance are recorded in
`startup.error` with a matching diagnostics entry and logged, and then startup
ends with a non-zero exit so a supervisor can act on the failure. A process left
listening with nothing behind it answers every request with 503 and puts the
reason somewhere only `/ready` can find it. Raw exception text is kept in server
logs, not the readiness payload.

A process supervisor can also wait on a ready file instead of polling. Pass
`--ready-file PATH` (or `HIPENGINE_READY_FILE`): stale files are removed when
startup begins, the file is created atomically by writing a temporary sibling
and renaming it once readiness is published, and it is removed on shutdown or a
startup/deferred-smoke failure. `hipengine serve` publishes the file only after
uvicorn has bound its listening socket; an embedded `create_app()` publishes it
from the lifespan.

For engines exposing service health, the `service` object reports
`accepting_requests`, `driver_alive`, `closing`, `closed`, and `failure`
(exception type or null). A failed, closing, or closed service returns
`status: "unavailable"` even after successful warmup. Startup evidence is kept;
live scheduler metrics are not queried from an unavailable service. This probe
does not load a model. Engines without the health hook retain startup-only
readiness and omit `service`.

## Diagnostics

Unsupported/unknown request fields, validation failures, and generation failures
log `REQUEST_FAILED` at warning or error level with status, code, parameter, and
message. To log full HTTP request and response payloads for local debugging, pass
`--debug` or set `HIPENGINE_DEBUG=1`:

```bash
HIPENGINE_DEBUG=1 hipengine serve --model /path/to/model
# or: hipengine serve --model /path/to/model --debug
```

Debug payload logs include prompts and generated text; do not enable them for
shared or sensitive deployments.

Server logs are colorized when the output is a supporting terminal. `--log-color`
(or `HIPENGINE_LOG_COLOR`) selects `auto` (default), `always`, or `never`:

```bash
hipengine serve --model /path/to/model --log-color always
```

`auto` colorizes a TTY only and honors `NO_COLOR` and `FORCE_COLOR`. `always`
also colorizes redirected output, which is what a `| tee` pane needs, at the cost
of writing ANSI codes into that file. `never` disables colorization. Styling only
adds ANSI codes, so the text is unchanged and `grep`, `cut`, and log shippers keep
working: level prefixes, the leading label of each structured line
(`REQUEST_INFO`, `MODEL_LOAD`, `REQUEST_FAILED`, `UNHANDLED_ERROR`, ...), and
model-load progress bars are styled. Inside a structured line the `key=` is
dimmed and its value is colored by what it says, so the numbers in a timing or
memory line read as one column: quantities in cyan with their unit dimmed,
`true`/`enabled` in green, `false`/`off` in yellow, absent markers such as `None`
or `pending` in gray, paths in blue, and other identifiers brightened.

To log one summary line per completed generation request, pass `--info` or set
`HIPENGINE_INFO=1`:

```bash
HIPENGINE_INFO=1 hipengine serve --model /path/to/model
# or: hipengine serve --model /path/to/model --info
```

Each line reports the endpoint, stream mode, served model, prompt and completion
token counts, backend prefill time and rate, server-observed time to first token
and stream window, wall time, the request's persistent KV allocation in the shared
pool, and the pool's own bytes, pages, pins, and growth count:

```text
INFO:     REQUEST_INFO: endpoint=/v1/chat/completions stream=true model=qwen3.8-27b tokens_in=49 tokens_out=51 prefill_ms=345.2 prefill_tok_s=142.0 ttft_ms=364.9 stream_decode_ms=5077.7 stream_tok_s=10.04 wall_ms=5442.6 kv_request_alloc_mib=16.0 kv_pool_gib=66.00 kv_pool_pages=4224 kv_pool_pinned_pages=4096 kv_pool_grows=0
```

`kv_request_alloc_mib` is the request's persistent KV allocation, meaning the
space it reserves in the shared pool for its own context. It is a capacity
number, not the bytes the prompt's tokens touched: the request above reserved
16 MiB for a short prompt, while a 7,975-token agent request reserving a much
larger context reported 2,560 MiB and grew the pool by one chunk.

Unlike `--debug`, `--info` never logs prompts, tool arguments, or generated text.
The summary needs no client cooperation: stream timing is tracked even when the
request did not ask for `stream_options.include_hipengine`. Phases the backend does
not report are omitted instead of logged as zero.

A live streamed request with countable tokens after its first chunk reports
`stream_decode_ms` and `stream_tok_s`: the window
between the first and last token the server delivered, which is the window the
client saw, with `ttft_ms` marking where it starts. That window equals the engine's
decode span only while the stream keeps moving. Known buffered output omits
these fields rather than reporting its flush speed. If the server cannot flush a token
while the engine is generating, the delivered tokens arrive in a burst, the window
shrinks, and the rate is inflated; an implausible `stream_tok_s` means a compressed
window, not a fast decode. The engine's own telemetry cannot substitute here, because
the `request_total_ms` it carries inside a stream is a prefill-time snapshot rather
than a decode span.

A blocking request has no first-token timestamp, so it reports `decode_ms` and
`decode_tok_s` derived from the engine's phase accounting instead
(`request_total_ms - prefill_ms`, which covers the whole blocking request). The two
field sets never appear on the same line, so a rate is always labelled with the
basis it was measured on.

### A request that gets stuck

If nothing finishes for 30 seconds while a generation request runs, the server
logs `REQUEST_STUCK` with the place where it stopped and the stacks of the
threads that run hipEngine. It needs no setting. The line names one of these:

| It says | What has stopped |
| --- | --- |
| `The GPU` | A thread waits for the GPU. The line says how long, in which function, and whether the compute queues were remapped. |
| `The engine` | The engine's thread has ended, or runs one step without waiting for the GPU. |
| `The engine's schedule` | The engine's thread runs, but gets nothing done for its requests. |
| `The request itself` | The engine has no work for the request: it was not submitted, its result was not picked up, or its client does not read. |

It is repeated after 1, 2, 4, ... minutes, and `REQUEST_STUCK is over` follows if
something finishes again. A slow request is not reported: each finished wait for
the GPU counts as progress.

### Engine command budget

The resident engine runs on a single driver thread, so a command the server issues
to it (tokenizing a prompt, preparing a context, submitting a batch) waits behind
whatever that thread is already doing. Preparing a context grows the KV pool and
captures graphs, and one scheduling tick prefills a chunk of a large prompt; both
can exceed half a minute on a long-context request. The budget is therefore a
liveness guard for a driver that has stopped making progress, not a bound on engine
work, and defaults to 300 seconds. Set
`HIPENGINE_ENGINE_COMMAND_TIMEOUT_SECONDS` to change it.

A command that waits longer than 10 seconds logs one diagnostic naming what blocked
it:

```text
WARNING:  ENGINE_COMMAND_SLOW: method=tokenize waited_ms=41230.5 driver_command=control:prepare driver_command_s=41.2 queued_commands=1 active_requests=0 driver_alive=yes
```

`driver_command` is the command occupying the driver thread, or `driver_tick_s` when
the driver is inside a scheduling tick; `queued_commands` and `active_requests` are
the service's own depth; and `driver_alive` separates a busy driver from a stopped
one. A command that exhausts its budget raises an error carrying the same detail,
and the server answers the request with a retryable HTTP 503 `engine_unavailable`,
because an engine that cannot answer is not the request's fault. The budget abandons the caller, not the work: the command
still runs on the driver thread once that thread is free.

Replay artifacts are separately opt-in. Pass `--replay-dir /path/to/replays` or
set `HIPENGINE_REPLAY_DIR` to write finite JSON artifacts for failed HTTP
requests, streaming SSE error events, and normal strict, structured-output, or
guided patch/diff result-validation failures such as `invalid_tool_call`,
`tool_required_not_satisfied`, or `schema_violation`. Artifacts use
`schema: "hipengine.replay.v1"` and include the request
method/path, redacted request JSON, prompt/tool-result hashes, served model id,
requested sampler and agentic control fields, seed fields, error or
result-validation metadata, finish details when available, completion/chat
prompt token counts when the engine is already loaded and supports counting,
explicit unavailable reasons otherwise, and a compact capability snapshot
including sampler/MTP compatibility, tokenizer-dependent tool/reasoning
controls, and cache/session support. Normal result-validation artifacts record
affected choice indexes and finish metadata, not generated assistant text.
Chat streams rejected by final tool validation or the streaming/final-parser
consistency check also include `result.generated_text_chunks`: the model text
chunks received before reasoning splitting and XML-to-JSON translation. This
preserves source boundaries for parser debugging; it does not execute tools or
retry the request. Errors raised earlier during generation do not include these
chunks.

The default `--replay-redaction hash` replaces every string value in the request
JSON, compact sampler/agentic-control payload, and generated text chunks with
SHA-256 and length metadata. `--replay-redaction none` stores raw strings and
should only be used in local, non-sensitive debugging sessions. Exact parser
replay requires `none`; hashes alone cannot recover the model's XML.

## Metrics and live-loop observability

Start the server with `--metrics prometheus` or
`HIPENGINE_METRICS=prometheus` to expose `GET /metrics`. The endpoint retains
additive HTTP request/token counters and generation-batcher queue gauges, then
adds one lock-consistent resident-loop snapshot when the loaded generator
supports it:

- `hipengine_resident_requests_*` exposes pending/admitted/active gauges plus
  cumulative admissions and reclaims;
- `hipengine_resident_bucket_*` exposes physical capacity, active rows,
  occupied/free slots, occupancy ratio, active mask, selected prefill/decode
  policy, and last work class;
- `hipengine_resident_work_{prefill,decode,reclaim}_total` counts committed model
  work classes;
- `hipengine_resident_request_latency_seconds` reports bounded p50/p95,
  count/sum, and max for queue time, submitted-to-first-token TTFT, per-row
  inter-token intervals, admitted-to-completion service time, and
  submitted-to-completion wall time;
- `hipengine_kv_pool_*` exposes current/high-water bytes and pages,
  free/refcounted/pinned pages, and grow/failure/shrink counts from the real
  scheduler-owned device pool;
- `hipengine_graph_bucket_*` exposes aggregate and stable-bucket current entries,
  captures, replay hits/calls, and invalidations;
- `hipengine_resident_route_total`, `hipengine_resident_fallback_total`, and
  `hipengine_resident_route_manifest_info` expose declared GGUF route/fallback
  decisions and the last detailed manifest identity.

The in-process `LLM.live_loop_snapshot()` returns the corresponding JSON-ready
scheduler and model-runner payload without forcing model load. It includes the
full active mask/slot map, a bounded 1,024-completion metadata history, exact
latency samples/summaries, complete dynamic-pool stats, full graph bucket keys,
and the detailed last execution manifest. It does not include prompt or
generated text.

## Current limitations

- `POST /v1/audio/songs` is outside the batched text path. One request runs at a
time on the resident pipeline, so a second concurrent request is refused with a
retryable 429 `engine_busy` rather than queued, and a song holds the pipeline for
its whole duration (minutes, not seconds). There is no streaming form: the
response is the finished song. The request carries the product's own sampling
arithmetic; phase-level overrides (`abc_sampling`, `semantic_sampling`) exist on
`LLM.generate_song()` and `LLM.song_generator()`, not on the HTTP body. A client
that disconnects stops the pipeline at the next stage or decode-loop boundary,
which is the same cooperative cancellation described below and not preemption of
a running kernel. A model that declares the `song` surface serves this endpoint
instead of the text endpoints, and a text model refuses it.
- Streaming responses necessarily send HTTP `200 OK` once the SSE stream starts;
  runtime failures after that point are reported as SSE error chunks and
  `REQUEST_FAILED` logs, not a different HTTP status.
- Request deadlines and detected client disconnects are enforced at server
  await/iteration boundaries and at PARO/GGUF cooperative decode boundaries.
  Already-running GPU kernels or a captured graph replay are not preempted
  mid-call.
- HTTP generation requests route through the in-process generation batcher.
  A generator advertising `supports_controlled_streaming` launches independent
  bounded stream producers against the same submit/poll model loop, so a new
  request can be admitted while a neighbor is decoding and a disconnected row
  can be reclaimed independently. Model transitions remain deliberately
  serialized by the resident loop's tick lock; this is continuous membership,
  not concurrent kernel execution. Generators without that contract retain the
  compatible prompt-list coalescer fallback. Backend batch width can be capped
  with `--max-active-requests`; app-local chat transcript sessions can be capped
  with `--max-chat-sessions`.
  Prometheus mode retains HTTP queue/backpressure and request outcome metrics;
  the resident-loop metric families and bounded JSON snapshot are documented in
  **Metrics and live-loop observability** above.
- PARO and GGUF sampling support `temperature`, `top_p`, `top_k`, `min_p`,
  `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `logit_bias`,
  `suppress_token_ids`, forced-token queues, `min_tokens` / `eos_token_id`,
  `seed`, and `n` through the host-logits compatibility path.
  Greedy-equivalent requests stay on each engine's graph/argmax fast path. PARO
  c=1 and scheduler-owned c>N serial per-slot decode use the native GPU sampler
  by default for supported sampled requests; set
  `HIPENGINE_QWEN35_NATIVE_SAMPLER=0` to force host sampling for rollback.
  True batched c>N sampling, GGUF,
  `top_logprobs`, suppress-token ids, min-token/EOS policy, forced-token queues,
  sequence-completion repair, JSON object close forcing, thinking-budget
  controls, and unsupported native filter combinations fall back to the host
  path. The capabilities manifest
  distinguishes native GPU pre-selection `processors` from
  `post_selection_controls` such as stop token ids and stop token sequences,
  which PARO c=1 native sampling checks after each selected token.
- The capabilities manifest reports `sampling.speculative_mtp` with
  `compatibility_guard: "supports_speculative_mtp_sampling"`, the complete typed
  plan, evidence links, strict fallback, and automatic decision. Automatic
  eligibility follows the model's evidence rows and implementation declarations.
  Blocking and streaming
  completion/chat share Generation-2 and report exact IDs/text plus terminal MTP
  telemetry and usage. Sampled MTP is supported in the BF16 gfx1151 scope
  described above; it is not general sampled support for every artifact or KV
  format. EOS terminates accepted chains without publishing later candidates.
  Logprobs, explicit token stops, forced-token queues, tool/structured
  constraints, and unsupported processor combinations retain AR fallback or a
  named explicit-capability error. The manifest's `incompatible_conditions`
  describes request restrictions; inert greedy `top_p`/`top_k`/`min_p`
  settings are not MTP blockers.
- `sampling.speculative` describes the generic draft-model provider configured
  by `--speculative-provider`, `--draft-model`, and
  `--speculative-candidate-budget`. It remains explicit-only through the
  top-level `speculative` request extension; `speculative_mtp` is a separate,
  mutually exclusive compatibility route. The Laguna DFlash provider takes four
  candidates, one request at a time, greedy sampling and BF16 K/V.
- The capabilities manifest reports `parallelism.tensor_parallel` as disabled
  with `world_size=1`, `mode="single_process"`, no collective backend, and a
  stable unsupported-feature list for multi-GPU weight/KV sharding, collectives,
  graph capture, and cross-rank session snapshots.
- Non-text chat content parts are rejected.
- OpenAI `stop` strings are always post-trimmed; when tokenizer access is
  available, one-token stops lower to runtime `stop_token_ids` and multi-token
  stops lower to suffix-matched `stop_token_sequences` for early runtime
  termination. PARO c=1 and serial per-slot c>N native sampling check the same
  metadata after token selection; GGUF GPU sampling still needs parity.
- Tokenizer-backed tool calling uses host canonical-envelope/name/root-JSON
  candidate constraints plus Qwen-style prompt markup and output parsing. Full
  function JSON Schema semantics remain post-generation. With tools enabled,
  malformed `<tool_call>` JSON fails closed as an invalid tool call; the common
  duplicated-start wrapper is
  repaired only when its inner tool JSON is otherwise valid, and pure outer
  Qwen template-control residue is removed only after at least one call parses.
- Unknown top-level request parameters are rejected instead of silently ignored.
- Completion `usage` is exact when every `GenerationOutput` exposes generated
  token IDs. Prompt usage and legacy completion fallback counting require the
  served engine's tokenizer/counting hooks; unsupported models return explicit
  diagnostics errors or zero-count usage placeholders.
- Model-specific tokenizer chat templates are not public yet. Chat messages are
  rendered with a Qwen-style `<|im_start|>...<|im_end|>` text template.

See [`PLAN.md`](PLAN.md) for the server-optional architecture invariant and
[`TESTING.md`](TESTING.md) for public API/server validation rules.
