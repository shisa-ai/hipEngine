---
status: current
owns: Sequence, scope, effort estimates and stopping points for execution and resource ownership campaigns.
---
# Refactor roadmap: from execution decisions to resource ownership

**24 December 2026.** The estimates and source spans below are from the planning snapshot at `a521ab2a2`.

| Campaign | Status | Done | Not done |
| --- | --- | --- | --- |
| A. Server lifecycle | Complete | One lifecycle ends every request; one stream object sends usage, errors and `[DONE]` (`571325f0e`). | |
| B. Resident session | Ownership defect fixed | One record says what the shared packed slots hold, which stopped text mixing between requests (`8221e5ce7`). | Splitting the session class further: deferred until a change needs it. |
| C. Adapters | Recovery rule shared | PARO now follows the same failure rule as the GGUF adapters (`3153e7f36`). | Construction, compatibility paths and shared preparation were not restructured: deferred until a defect or repeated change shows the need. |
| D. Shared engine | Two lifecycle gaps fixed | Whole-model work waits for an idle engine, within the queue bound, and is dropped when its caller leaves (`d97993d0f`, `0f4ed6ba5`). | Restructuring the engine loop: no evidence for it. |

The server and runtime face different versions of the same problem. A generator can finish while the HTTP response still fails. A device kernel can finish while the result still needs to be published or discarded. In each case, find the component that knows the outcome and give it responsibility for the transition.

## Campaign records

- [Execution decisions: plan and review procedure](EXECUTION-DECISION-REFACTOR.md) — the original work order, baseline checks and rollback criteria.
- [Execution decisions: post-mortem](EXECUTION-DECISION-POSTMORTEM.md) — what became easier to change, defects found and regression lessons.

Keep new plans and post-mortems for this series here. Link them above when work starts. Keep current subsystem contracts in [Architecture](../../ARCHITECTURE.md) and its references, and individual removal conditions in the [cleanup ledger](../../REFACTOR.md). This roadmap records priorities, not new execution rules.

## Effort and order

| Proposed campaign | Relative effort | Projected active time | Main uncertainty |
| --- | ---: | ---: | --- |
| A. Server lifecycle and orchestration, remaining work | 0.15–0.30× | 2–3 h | Sharing stream completion without changing event order |
| B. Qwen resident-session ownership | 0.45–0.85× | 5–9 h | Device lifetimes, replay and performance validation |
| C. Generation and speculative adapters | 0.25–0.50× | 3–5 h | Which paths genuinely share execution semantics |
| D. Shared engine and scheduling | 0.15–0.30× | 2–3 h | Cancellation races and publication across queues |
| **A + B, then reassess** | **0.60–1.15×** | **6–12 h** | |
| **A through D if all are justified** | **1.00–1.95×** | **10–20 h** | |

**What 1× means.** On `zbook`, the branch range `b019a18a4..a521ab2a2` contained 87 commits: 50 fixes, 11 refactors, 12 tests, 11 documentation changes and 3 features by subject prefix. The net diff under `hipengine/` touched 79 files, with 19,347 lines added and 17,556 removed. The earliest and latest author timestamps were 29.4 hours apart. Reproduce with:

```sh
range=b019a18a4..a521ab2a2
git log --format='%at %s' "$range" | sort -n
git diff --shortstat "$range" -- hipengine/
git log --format= --name-only "$range" -- hipengine/ | sort | uniq -c | sort -rn | head
```

The ratios are engineering estimates; plan by them. The hours multiply each range by 10.5 h, rounded after summing. That is the 29.4 h span without its six gaps of more than an hour between commits, which total 19.0 h. The cutoff matters: dropping gaps over 30 minutes leaves 7.8 h, and over two hours 13.5 h. Commit times cannot show unattended work inside a gap or idle time between close commits, so the hours are a rough guide, not labor or compute cost. Waiting for review, a lead decision or a free GPU comes on top. The projections assume comparable staffing and GPU access, no new algorithms and no change to the numerical schedules. Budget for defects uncovered during extraction; commit counts alone cannot tell us what fraction of time went into fixes. Refresh each estimate against a new baseline before starting it.

## A. Finish the server lifecycle

At the snapshot, `server/api.py` had changed in 31 commits. Its `create_app()` still spanned 5,262 lines, including 837 for `eager_load_model()` and separate single- and multiple-choice chat stream handlers. The reason to extract them is that a change to one request outcome still reaches several handlers.

Already in place at `c60ef375f`:

- `SpeculationIntent` carries what the client asked for to the engine call, separate from the route decision and the dispatch record. An explicit request runs or gets a named refusal (`41c6bb686`; `9c029eb0d` closed the case where a provider had some sampling controls but not the requested one).
- `error_payloads._failure_http_error` maps every typed failure to its answer (`95dbc46fd`), and every emitted code has a retry verdict (`5de9b6a8f`).
- `_RequestOutcome` counts a request once, when its response ends (`c60ef375f`).

Done in `571325f0e`, `866db0ab2` and `d97993d0f`:

- `_RequestLifecycle` owns the deadline, cancellation, cleanup and the single count. `GenerationStream` alone sends usage, error events and `[DONE]`. The [architecture owner table](../../ARCHITECTURE.md) lists the modules.
- Buffered answers, chat streams, media chat, tool and reasoning formatting live outside `create_app()`, which fell from 5,262 to 841 lines.
- Model loading, smoke checks and readiness moved to `server/startup.py`.

Defects found and fixed on the way: streamed chat turns were missing from stored sessions; a tool call cut off by the token limit ended as a finished call; a cancelled multi-choice stream lost its usage; a stream nobody read never ended its request; and image generation ran beside resident text, which could close the engine.

**Done when:** a change to how a request ends is made in one place for all response modes. A failure after successful generation must still produce one failed request and, on a stream, an error event; `tests/test_integration_server_failure_ownership.py` holds that. Exercise buffered and streaming responses, single and multiple choices, cancellation, deadlines and failures before and after headers. Compare the live HTTP surface with the pinned baseline, including the route actually used.

## B. Give resident state transitions explicit owners

`runtime/qwen35_gguf_runner.py` spanned 37,153 lines; `Qwen35GGUFResidentSession` alone spanned 17,746. The [runtime boundary map](../../reference/QWEN-GGUF-RUNTIME.md) already separates storage, planning, layer execution and diagnostics. Keep those owners. Focus on who may change the state and when.

| Sequence | Question the next change should answer locally | Regression to exercise |
| --- | --- | --- |
| Root and slot lifetimes | Who allocates, lends, replaces and releases each buffer? | Close borrowed slots in different orders; fail a replacement upload before publication. |
| Packed decode | Who binds rows, advances positions and publishes or discards pending writes? | Flush after a layout change without rewriting shared prefixes. |
| Verification | Which state is provisional, committed or already visible? | Inject failures on both sides of acceptance and publication; check for lost or repeated tokens. |
| Prefill | Which preparation and completion rules are common to the different schedules? | Compare cold, reused and gapped layouts, including interrupted and resumed work. |
| Graph replay | What invalidates captured pointers before storage changes? | Grow or replace a workspace, then exercise replay and teardown. |

### What B found

Prefill, decode, verification and graph replay share the same packed slots. Each kept its own notes on their contents, and none updated the others. When two decode groups alternated, one read or replayed the other's rows. On Qwen3.8-27B through `hipengine serve`, two plain and two MTP requests gave text mixed from different prompts or HTTP 500. One MTP request beside two plain ones garbled plain text in 6 of 6 runs. `origin/main` at `4f35216d0` did the same.

`PackedSlots` replaced those notes; the [boundary map](../../reference/QWEN-GGUF-RUNTIME.md#what-the-packed-slots-hold) states its rules. The other rows of the table needed no new owner:

| Transition | Owner | Held by |
| --- | --- | --- |
| Root and slot lifetimes | `CanonicalResidentState`; only the root frees | `test_unit_qwen35_gguf_state_storage.py` |
| Packed decode | `PackedSlots` | `test_unit_gguf_packed_churn_reuse.py`, `test_unit_gguf_packed_verify_layout.py` |
| Verification | `PackedSlots` for rows, the state journal for undo | `test_unit_gguf_packed_churn_reuse.py`, `test_unit_qwen35_gguf_mtp2_c1_journal.py` |
| Prefill | `PackedSlots`; suspended state in its own checkpoint | `test_unit_gguf_resumable_layer_outer_prefill.py` |
| Graph replay | `Qwen35GGUFGraphLifetime`; closed when the slots change hands | `test_unit_gguf_packed_workspace_stability.py`, `test_unit_gguf_packed_decode_graph.py` |

The lesson matches A's: every single-group test passed. Only two groups side by side showed the defect, so test shared state with two users.

**Done when:** each transition has an identifiable owner, a failure path and a test. Check scalar and packed execution across widths, prefix reuse, speculation and replay through the production entry point. Compare allocation behavior, memory use, throughput and latency on the same host. Extra synchronization or copies can erase the value of an otherwise clean extraction.

### What it costs

Measured through `hipengine serve` on one gfx1151 host, comparing `d97993d0f` with `d9154c5bb` in alternating fresh servers. Medians of 2 or 3 servers per side, three timed repeats each:

| Workload | Qwen3.8-27B tok/s | Qwen3.6-35B-A3B tok/s |
| --- | --- | --- |
| One plain request | 10.20 → 10.15 | 47.85 → 47.99 |
| One MTP request | 18.51 → 18.78 | 47.97 → 48.15 |
| Four plain requests | 24.53 → 24.50 | 80.28 → 80.18 |
| Four MTP requests | 24.11 → 24.11 | 80.02 → 79.95 |

The 35B model accepts the MTP setting but runs no MTP cycles, so its MTP rows are plain decoding.

The old code gave wrong text for two groups at once, so it is no reference there. Compared with running the same groups one after the other on the fixed code, medians of three:

| Two groups together | 27B | 35B |
| --- | --- | --- |
| 2 plain + 1 MTP | 0.91 of the time | 0.79 |
| 2 plain + 2 MTP | 0.97 | 0.70 |

Taking turns therefore costs no more than waiting in line, but on the 27B it gives up most of the gain from batching: one group of four takes 9.9 s where two groups of two take 14.2 s. Device memory did not change over 20 and 32 mixed requests.

`tests/test_live_gguf_mixed_decode_groups.py` keeps the reproduction: groups joining, leaving, repeating prompts and being cancelled. Before the fix 10 of its first 17 cases failed. It also checks that MTP drafted, that the groups overlapped and that the deadline ended a running request, so a fallback cannot pass it.

## C. Simplify model and speculative adapters if duplication remains

The Qwen bring-up generator and resident model runner in `generation/qwen35_gguf.py` spanned 5,631 and 7,041 lines respectively. `generation/qwen35_gguf_mtp2.py` changed in 15 commits. After B, trace one request through direct, scheduled and packed generation before extracting anything shared.

Separate construction and capacity planning from execution. Share preparation, publication and failure handling where the contracts match. Keep draft arithmetic, hidden-state alignment and model-specific state restoration with the adapter. Trace compatibility callers before removing a path.

**Done when:** changing a shared acceptance or recovery rule no longer requires parallel policy edits across single, batch, dense and mixture-of-experts paths. Validate the relevant variants independently; shared policy does not imply identical kernels.

**Outcome.** Only the acceptance and recovery question was answered. `speculative_failure.py` already decides fallback and retirement for both GGUF adapters, and `speculative/transaction.py` owns commit and undo. PARO was the exception: it continued autoregressively after any failure, including a device fault, a failed restore and partly recorded tokens. It now applies the same rule (`3153e7f36`). The other items in this section are deferred, not resolved.

## D. Revisit the shared generation engine only for remaining gaps

Trace submission through `generation/engine_service.py`, `generation/engine_loop.py` and `generation/batch_scheduler.py`. Distinguish selection, state mutation, scheduler commit, output publication and client delivery. Preserve the distinction between HTTP backpressure and device admission.

**Done when:** cancellation at each boundary retires a request once, published tokens survive recovery, and request-local failures do not unnecessarily close the service. Use the [failure containment contract](../../reference/EXECUTION-OWNERSHIP.md) to check which failures really do require shutdown. If A–C already establish these properties, skip D.

**Outcome.** No restructuring, but real lifecycle gaps. Image generation drove the whole model between the steps of resident text; it now waits for an idle engine (`d97993d0f`). That fix had two defects of its own, found in review and fixed in `0f4ed6ba5`: waiting work escaped `command_queue_size`, and an image ran after its caller had timed out. A command is now claimed once, by the driver that starts it or the caller that leaves. A second review found that a command moving to the held list briefly gave up its place in the queue; it now keeps one reservation until it runs or is dropped.

Two decode groups still take turns on one set of slots and copy state at every switch. [What it costs](#what-it-costs) is measured. It is a possible performance campaign, not part of this refactor. Profile first: state imports and writebacks, graph capture after each switch, combining compatible plain and speculative rows, and what a second workspace would cost in memory.

## Starting and closing a campaign

Start with a reproduced defect or a history of fixes that repeatedly missed a
consumer. Name the owner, the obligation the change should remove, the baseline
and the stopping point. Keep unrelated optimizations separate.

For shared resources, concurrency or recovery, ask for an independent review
of the handoff most likely to fail. Give the reviewer a revision range and
the contract to challenge, not just the implementation summary. The lead can
request a [deeper audit](../../../audit/README.md#periodic-ownership-review)
when a pattern spans multiple changes.

At closeout, separate what changed from what was verified. List skipped paths
and the missing model, hardware or check needed to cover them. Cite the ancestor
and reproduction for pre-existing failures. Distinguish deferred work from
work that investigation showed was unnecessary. Record reusable rules in the
current subsystem or testing docs, not only in the post-mortem.

## Evidence and stopping rule

Source spans above count the definition line through the last body line (`ast` on `git show a521ab2a2:hipengine/<path>`). Use `scripts/code_graph.py impact`, `fields` and `state` to choose what to inspect. A short list does not establish safety.

Test the ending as well as the answer. The first version of the single-count change passed every test while still counting a request twice when formatting failed after generation, because no test failed at that point. For each owner, inject a failure on both sides of the moment it takes over.

For each extraction, pin the revision, model, host and route. Reproduce defects first and land their fixes separately. Exercise `hipengine.LLM.generate()` or `hipengine serve` and check the selected route and fallback reason. Follow [Testing](../../TESTING.md), [Benchmarking](../../BENCHMARK.md) and the [production quality gate](../../EXECUTION-PROFILES.md#4-the-production-quality-gate). Require identity for explicitly exact comparisons; do not use it as the general quality criterion across arithmetic variants.

Stop when the next change is local and the relevant failure and performance checks hold. Open a separate campaign for cache retention, dispatch planning or cross-model consolidation only when a concrete defect, repeated implementation cost or measured bottleneck warrants it. Preserve `KVLiveSpans`, the four-axis registry and model-specific numerical schedules. File size alone does not justify a rewrite.
