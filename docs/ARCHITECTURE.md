---
status: current
owns: Architecture navigation, production subsystem ownership, dependency boundaries, and the distinction between kernel selection and request lifecycle.
---
# Architecture and subsystem boundaries

Start here to find the owner of a change. [PLAN.md](PLAN.md) owns architectural
invariants and the roadmap; this page describes the implemented boundaries and
links to their contracts. Kernel selection is only one boundary: request
scheduling, cache ownership and speculative transactions have separate owners.

## Kernel selection versus model and subsystem composition

The kernel registry key is **`(backend, layer, quant, variant)`**:

| Key component | Selects | Source |
| --- | --- | --- |
| Backend | Hardware implementation and launch support | `hipengine/kernels/backends.py`, peer backend trees |
| Layer | Operation or fused operation family | `hipengine/kernels/registry.py`, layer registrations |
| Quant | Operand representation and supported numerical format | Quant plugins, loading contracts and kernel registration |
| Variant | Implementation within the other three coordinates | Kernel registry plus execution-profile selection |

Model plugins separately declare model geometry, layer sequence, tensor mapping
and generation factories. A model family is not a fifth kernel-key field.
Execution profiles select variants; they are not another registry axis either.
See [PLAN: extensibility](PLAN.md#extensibility-design) and
[execution profiles](EXECUTION-PROFILES.md).

These keys answer **which implementation can execute an operation**. They do not
own admission queues, cache leases, cancellation, retained prefixes or speculative
commit points. Those are subsystem contracts. Do not encode a lifecycle policy as
a new kernel variant or add model/backend branches to the scheduler.

Whole-library JIT artifacts have a separate ownership boundary. Backend source
families such as `evie_ops`, `surya_ops`, `qwen35_linear_attn_conv` and
`qwen35_linear_attn_gdn` compile to shared objects. `hipengine.core.build` owns
compilation, target-architecture resolution, build identity and the loaded-library
cache. Repeated builds with the same identity reuse the cached handle until
explicit invalidation; invalidation drops cache references but does not replace
handles already held by runners or callers. Implicit launch wrappers continue
to resolve against the current build-affecting environment on each call. Raw
source paths, flags, profile, target architecture and compiler identity select
distinct cached builds; no single process-wide handle replaces those identities.
An explicit `library=` override pins that launch to the supplied object and
bypasses implicit resolution. Changing source bytes at the same path requires
`invalidate_build_resolution()` or a forced build before implicit reuse. An
explicit compiler-version call also updates the process default; invalidate
cached implicit resolutions before relying on that new default. Invalidation
keeps the compiler-version pin itself.

`EvieRunner` and `SuryaGpuRunner` explicitly hold the library references used by
their launch wrappers for the runner lifetime. Both accept injected `library`,
`conv_library` and `gdn_library` handles; Surya additionally builds and holds
`surya_library`. Their `close()` methods release device resources, not library
handles. These specialized HIP runtimes use backend-tree builders directly;
whole-library construction is not a second operation registry or a fifth kernel
axis. A non-HIP port must provide a backend selection boundary without changing
these library lifetime contracts.

## Production request path

```text
LLM / HTTP transport
  -> model-selected generator and construction owner
  -> EngineService -> SubmitPollTextGenerator -> ResidentEngineLoop
  -> BatchScheduler and model-family resident adapter
  -> model executor + session/state owners
  -> resolved kernel implementations

Resident adapters coordinate with:
  KV storage/retention owners      reserve, bind, publish, reclaim
  speculative target/provider     propose, verify, accept, commit or rollback
  sampling and finish handling    request-local randomness, stops and outputs
```

This is an ownership map, not a promise that every family uses identical class
names or every request executes every stage. Streaming, speech and multimodal
families expose additional boundaries. In particular, "runner" can name either
a scheduler-facing resident adapter or a lower-level model executor; inspect its
callers rather than inferring ownership from the filename.

A model with one session per request does not need a runner of its own. It writes an
answer as a *frame* (`generation/frames.py`): a generator that asks for passes, says how far
it has read its prompt, and hands over its tokens. `FrameRunner` connects frames to the
scheduler, and gives the model the passes that were asked for at the same time together, so it
can read its weights once for all of them. `generation/session_text.py` is such a frame for
models that implement `TextSession`. A step of several sessions keeps each row's arithmetic
where the kernels allow it, so that an answer does not depend on its neighbours.

## Subsystem map

| Subsystem | Owns | Must delegate | Start here |
| --- | --- | --- | --- |
| Model routing | Which models are listed, their GPU, load, drain and unload, forwarding to one worker process per model | Everything about a model and its requests (the worker, `hipengine/server/`); the router opens no GPU | `hipengine/router/pool.py` (states and placement), `hipengine/router/worker.py` (process lifetime), `hipengine/router/app.py`; [several models](API.md#several-models) |
| Public API and transport | Request validation, HTTP errors, transport backpressure, disconnect signals | Device scheduling and model state | `hipengine/llm.py`, `hipengine/server/api.py` (routes), `hipengine/server/admission.py`, `hipengine/server/schemas.py`; [API](API.md) |
| Speculative routing | Carrying request intent, plan admission at the realized width, breaker and operator rollback, what the engine is sent | Queueing and grouping (`batcher.py`), depth and physical groups (generation engine) | `hipengine/server/speculation_intent.py`, `hipengine/server/speculation_routing.py`; [MTP serving](MTP-SERVING.md) |
| Speculative failure outcome | Whether a failed cycle may continue autoregressively, and which requests are lost | Undoing the cycle and rebuilding the target (adapter), proving the device is quiet (runner), retiring requests (engine loop) | `hipengine/generation/speculative_failure.py`; [execution ownership](reference/EXECUTION-OWNERSHIP.md) |
| Construction | Temporary ownership until generator, driver and service publication; setup-error cleanup | Model loading and declared capabilities | `hipengine/generation/construction.py`; [construction evidence](campaigns/MAIN-PATH-OWNERSHIP-EVIDENCE.md) |
| Generation engine | Request identity, scheduling, cancellation, outputs and scheduler commit boundaries | Format-specific memory pricing, layer arithmetic and draft execution | `hipengine/generation/engine_service.py`, `hipengine/generation/engine_loop.py`, `hipengine/generation/decode_groups.py` (which rows run together), `hipengine/generation/batch_scheduler.py`; [Generation 2](reference/CONCURRENCY2.md) |
| Model/loading/quant | Architecture, tensor mapping, materialization and invocation contracts | Request queues and cross-request state | `hipengine/models/`, `hipengine/loading/`, `hipengine/quant/`; [PLAN](PLAN.md#extensibility-design) |
| Family runtime | Weights, layer execution, request/session state and model-specific transaction operations | Shared admission, lease accounting and speculative-cycle policy | `hipengine/runtime/`; [Qwen runtime boundaries](reference/QWEN-GGUF-RUNTIME.md) |
| Layer execution | Scalar attention and shared row feed-forward schedules over explicit weights, scratch and selected operations | Registry policy, session lifetime and full-stack composition | `hipengine/runtime/qwen35_gguf_layer_attn.py`, `hipengine/runtime/qwen35_gguf_layer_ffn.py`; [Qwen runtime boundaries](reference/QWEN-GGUF-RUNTIME.md) |
| Diagnostic readback and timing | Host snapshots, report schemas, standalone probe resources and stage recorder storage | Session mutation, kernel selection and placement of timing intervals | `hipengine/runtime/qwen35_gguf_capture.py`, `hipengine/runtime/qwen35_gguf_probe.py`, `hipengine/runtime/qwen35_gguf_timing.py`; [Qwen runtime boundaries](reference/QWEN-GGUF-RUNTIME.md) |
| Resident state storage | Root/slot bindings, provisional verifier buffers, prefix snapshots and rollback backing | Kernel launches, scheduler publication and speculative cycle decisions | `hipengine/runtime/qwen35_gguf_state.py`, `hipengine/runtime/qwen35_gguf_prefix_state.py`; [Qwen runtime boundaries](reference/QWEN-GGUF-RUNTIME.md) |
| Scratch planning | Geometry, ordered owner sizes and prefill lifetime/alias layouts | Policy selection, device allocation and publication | `hipengine/runtime/qwen35_gguf_planning.py`, `hipengine/runtime/qwen35_gguf_prefill_plan.py`; [Qwen runtime boundaries](reference/QWEN-GGUF-RUNTIME.md) |
| KV storage and retention | Pools, leases, live spans, payload layouts, retention state, prefix references and reclamation | Attention computation and public queues | `hipengine/kvcache/` (`prompt_reuse.py` decides what is stored, restored and dropped for every family that stores prompts; `prompt_parts.py` copies or shares each kind of state; `prefix_store.py` owns what is stored; a session only describes its K/V cache and any state beyond it); [KV/DMS integration](reference/KV-DMS-INTEGRATION.md) |
| Speculative decoding | Candidate/frontier contracts, cycle accounting, shared checkpoint/graph ownership and capability-bounded depth | Provider arithmetic, hidden alignment and target-state copy/restore | `hipengine/speculative/`; [shared consumers](reference/SHARED-SPECULATIVE-OPTIMIZATION.md), [SPECDEC2](reference/SPECDEC2.md) |
| Sampling and finish | Per-request sampling history/randomness, constraints, stop/EOS and output accounting | Model logits and device implementations | `hipengine/generation/sampling.py`, `hipengine/generation/finish.py`, `hipengine/speculative/sampling.py` |
| Device/core | Device buffers, streams, graph primitives, copies, compiler/build interfaces and recovery of stalled gfx1151 queues | Model policy and request admission | `hipengine/core/`; stall recovery in `hipengine/core/gpu_stall.py`; [testing contracts](TESTING.md) |

The shared engine does not replace HTTP backpressure: the transport can reject or
queue clients while the scheduler separately admits device work. Conversely,
BF16, INT8 and DMS storage must not each introduce another request scheduler.

## State and lifetime boundaries

`hipengine/server/schemas.py` owns the OpenAI request models and depends only on
Pydantic and standard-library types. Importing it does not load the application,
generation service or model runtime. `hipengine.server` lazily exports the app
factory/configuration; `hipengine/server/json_schema.py` owns pure JSON Schema subset and value
validation for structured outputs and tool parameters, with standard-library
dependencies only. `hipengine/server/chat_result_policy.py` validates tool and
structured results over normalized policy records and pure parser output. The
application keeps ordered request validation, lazy active-field normalization,
HTTP errors, finish policy and response shaping. Live HTTP queues and request/
resource lifetimes remain in the application; device scheduling stays in the
existing generation service.

Server speculation is split by question. `hipengine/server/engine_probes.py` asks
the loaded engine what it supports, `hipengine/server/speculation_intent.py`
records what the client asked for, `hipengine/server/speculation_routing.py`
decides what one request does, `hipengine/server/mtp_accounting.py` reads what it
drafted, and `hipengine/server/speculation_report.py` tells the client. None of
them imports the application at runtime.

A provider may change the depth of a planned chain after seeing its drafts, within
an envelope set before drafting. The capability declares `max_adaptive_candidates`,
the planner admits `max_candidate_counts` for the room this request has, the adapter
reserves for that depth, and the engine loop refuses a deeper chain before the target
runs.

An independent provider declares the request sizes it can run as `request_limits` in
its capabilities. Server routing reads them: a request that does not fit decodes
autoregressively, or is refused if it named the provider.

DFlash2 prompt reuse has one owner per part. The target session says where its K/V
rows and recurrent states are, and the drafter where its context window is.
`hipengine/generation/qwen35_gguf_dflash2_prompts.py` puts the three together as the
state of one request. `PromptReuse` decides which positions to keep, match and evict,
and owns the copies. They belong to the provider, so they outlive the session and the
drafter that made them.

`SpeculationIntent` is read from the request once and travels unchanged with it
to the engine call. A plan, a route decision and `SamplingParams` are derived and
get replaced, so do not work out from them what the client asked for. A request
for speculation by name that cannot run raises `SpeculationRefused`, whose
`refusal` says whether fewer rows might still be admitted.

The engine, the queue and speculation routing raise typed exceptions that say
what happened, such as `GenerationQueueRefused` or `MemoryAdmissionRefused`.
Only `error_payloads._failure_http_error` turns one into a status code, so a
new failure type is mapped there and every endpoint answers it alike.

A generation request has one `_RequestLifecycle` (`request_control.py`). It
holds the deadline and cancellation, runs the cleanup and failure hooks an
endpoint registers, and counts the request once, when its response ends, fails
or is dropped by the client. A streamed response outlives its endpoint, so
`GenerationStream` takes the lifecycle over: it alone sends usage, error events
and `[DONE]`, and ends the request before the last event. The generators it
wraps yield only the answer and raise on failure.

`hipengine/server/api.py` holds `create_app`, which wires the owners together
and registers routes. The other server
modules are layered below it without import cycles, and each name is imported
from the module that defines it, not through `api.py`
([`tests/test_unit_server_pure_owner_consumers.py`](../tests/test_unit_server_pure_owner_consumers.py)).
To find an owner:

| Question | Module in `hipengine/server/` |
| --- | --- |
| Is the request valid and admitted? | `admission.py`, `structured_requests.py`, `continuations.py`, `request_vocabulary.py` |
| What does the model see? | `chat_prompt.py`, `thinking.py`, `prompt_tokens.py` |
| How is it sampled and stopped? | `request_sampling.py`, `finish.py` |
| Which steps does an endpoint take? | `completion_endpoint.py`, `chat_endpoint.py`, `chat_media_endpoint.py` |
| When does it run, and how does it end early? | `generation_service.py` (admission, route, submission), `batcher.py`, `request_control.py`, `engine_calls.py` |
| How is chat output read, streamed and stored? | `chat_answer.py`, `chat_stream.py`, `chat_context.py`, `chat_sessions.py`, `continuation_handles.py` |
| How does a response fail or end? | `failure_reporting.py`, `generation_stream.py`, `error_payloads.py` |
| How does the model load and become ready? | `model_startup.py`, `resident_context.py`, `load_progress.py` |
| What does the client get back? | `buffered_response.py`, `sse.py`, `tool_results.py`, `logprob_payloads.py`, `usage.py` |
| What does the server report about itself? | `capability_manifest.py`, `capability_report.py`, `metrics_collection.py`, `startup.py`, `request_log.py`, `replay.py`, `diagnostics.py` |

## Tracing a change

`python3 scripts/code_graph.py` reads the source and answers what a change can
reach. Most defects found while separating execution decisions were not import
problems: a fact was missing from the object that crossed a boundary, or one
decision was made in several places. Start with the data.

| Question | Command |
| --- | --- |
| What should I read after this edit? Which copies and tests does it touch? | `impact`, `impact OLD..NEW` (`--json` for scripts) |
| Where is this object built, copied or listed, and which fields does each place leave out? | `fields RowSamplingState`, `fields SamplingParams.seed` |
| Which objects are rebuilt by hand and can lose a field? Which `getattr` probes can only return their default? | `contracts [PREFIX]` |
| Who writes and reads this payload key? | `key static_intent_allowed` |
| Who writes and reads this attribute, class or closure state? | `state retire_ids`, `state _GenerationBatcher`, `state create_app`, `state Qwen35GGUFResidentSession._position` |
| Who uses this definition? | `symbol ServerConfig` |
| What does this module depend on, and why? | `module server/batcher.py`, `path server.api kvcache` |
| What should be cleaned up next? | `hotspots [PREFIX]` |

`contracts` lists places to check, not defects: a copy may set the field
afterwards, or the route may refuse it. The same holds for keys and payloads
that list fields by hand.

`impact` ranks unchanged functions by how specifically they relate to the edited
lines: callers, callees, rare shared names, same-named implementations, and code
that sorts exceptions when a raise changes. It treats a changed field or module
constant the same way: who reads it, which constructor calls take the new default
or pass fields by position, and which tests name it. For a range it reads the
tests of the newer revision; `--current-tests` uses this checkout's.

It is a reading list, not a gate, and a short list does not show that an edit is
safe. `scripts/code_graph_eval.py` scores it on past edits that a later commit
had to correct.

| Lifetime | Typical resources | Release/transfer boundary |
| --- | --- | --- |
| Model/load | Materialized weights, shared provider uploads, selected implementations | Generator/runtime shutdown after their borrowers |
| Resident execution | Prepared scratch, slot views, reusable graph buckets, dense pool backing | Resident owner teardown; not necessarily every request completion |
| Request | Lease, logical position, compact retention state, sampling history | Completion, cancellation or contained failure reclaims only that request. If the reclaim itself fails (`SubmissionReclaimFailed`), the engine service stops: nobody knows what is still held |
| Work item | Transient prefill/verification buffers and resource claims | Completion or failure of the work that acquired them |
| Transaction | Provisional target/provider state, append journals and selected-row state | Accepted commit or rollback; publication follows successful state operations |
| Prefix cache | Detached snapshots, sliding windows, referenced immutable pages or owned compact payloads | Cache eviction/pressure/close, independently of the source request. [One owner](campaigns/refactor/PREFIX-OWNERSHIP.md#the-life-of-a-stored-state) from allocation to release |

A speculative transaction is larger than KV: recurrent/convolution state,
provider caches, position cursors and sampling state can also participate.
`hipengine/speculative/transaction.py` provides shared records and completed-
checkpoint journal ownership. Model adapters supply legal checkpoint/restore
operations; they must not use dense append truncation for a state that needs a
real recurrent-state restore. Packed routes can retain their own transaction
owner instead of acquiring a second undo journal. Inkling uses `provisional_prefix`
to pass the first rejected position to that owner. Cancellation rejects the
whole window, even if the verifier already selected a prefix.

For [Inkling GGUF](campaigns/SHARED-EXECUTION-ARCHITECTURE.md), each committed
session owns its decode graph and history. `decode_rows` replays independent
sessions in sequence before sharing a supported vocabulary projection. A
scratch allocation change invalidates graphs that captured the old addresses.
Explicit DSpark requests use serial target verification. The draft consumes
borrowed graph features synchronously, stores committed context in per-session
rings and keeps proposal rows in scratch. The host supplies token embeddings
and reviews ambiguous vocabulary scores. The experimental packed verifier
uses the family undo journal; advancing a device cursor alone cannot restore
convolution history.

## What is shared, and what is not

- **KV:** shared pools, resource claims, prefix ownership and `KVLiveSpans` are
  real reusable machinery. Physical layouts and model state remain specialized.
  `KVCacheBackend` and the generic dense/DMS resident wrappers are tested library
  contracts, but the Qwen production route does not uniformly enter through those
  wrappers. Its sessions integrate the compact backend directly. See the
  [production consumer map](reference/KV-DMS-INTEGRATION.md).
- **DMS:** retention decisions change live positions and compact extents; DMS is
  not just an INT8 codec. The sidecar/model geometry contract and compact-store
  operations remain separate from scheduler identity and session retirement.
- **Speculation:** prompt chunk validation, completed checkpoints, graph-cache
  lifecycle, packing, acceptance/accounting and depth planning can be shared.
  NextN, assistant heads and DFlash still own different hidden/cache semantics.
  The [consumer matrix](reference/SHARED-SPECULATIVE-OPTIMIZATION.md#source-backed-consumer-matrix)
  records actual adopters and non-applicable mechanisms. A module's existence is
  not evidence that every provider uses it.
- **Model execution:** Qwen hybrid GGUF/PARO, Qwen4 experimental, Gemma, Laguna
  and other families retain separate executors. Share a component only after its
  inputs, state ownership and numerical contract match; do not replace them with
  a universal runner full of family branches.

## Where to put a change

1. Identify whether it changes implementation selection, request policy,
   resource lifetime, storage semantics or model arithmetic.
2. Find the owner in the table; trace one production caller and its teardown.
3. For sharing, identify at least two compatible consumers and the old duplicate
   path to remove. Prefer explicit inputs and composition to mixins with hidden
   shared attributes.
4. Test refusal before publication, cancellation/neighbor isolation, partial
   failure, commit/rollback and cleanup as applicable. Exercise the public route;
   source-only tests or simulator coverage do not establish serving integration.
5. Keep numerical changes separate from ownership refactors. Run the relevant
   [testing](TESTING.md) and [optimization gates](OPTIMIZATION.md) when applicable.

### When a small change reaches many modules

Ask which modules need the new fact and which are making the same decision
again. For example:

- **Request controls:** keep the original intent through lowering and
  regrouping. Admission decides what can run at the realized width. Report
  what dispatch actually did, including fallback, from its result.
- **Batch compatibility:** if every row runs with the first row's settings,
  distinguish new fields by default. Exclude one only when the batch composes
  it or each row retains its own value. Check other projections such as cache
  keys and checkpoints against their own reuse or restore rules.
- **Resource lifetime:** a queue reservation travels with waiting work even
  between queues. A slot view borrows storage; the owner releases it. Prepare
  a replacement before publishing it and keep the old resource valid until
  its users finish. If restoration fails, refuse unsafe continuation.

When sibling paths repeatedly need the same fix, share the rule where their
contracts match. Keep different numerical schedules separate. If the fix
would require a broader redesign, record the repeated change and its cost
for [periodic review](../audit/README.md#periodic-ownership-review) rather
than widening the current task.

## Scope of the current cleanup

The Qwen cleanup separated physical KV storage and scratch/capacity planning,
then integrated DMS configuration, session acquisition, early refusal and request
retirement with the existing Qwen lifecycle. It did not implement packed DMS,
make the typed DMS API support every metadata-path composition, unify every model
runtime, or replace all production adapters with `KVCacheBackend` wrappers.
Remaining boundaries and validation limitations are recorded in
[KV/DMS integration](reference/KV-DMS-INTEGRATION.md#remaining-boundaries).
