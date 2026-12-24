---
status: current
owns: Sequence, scope, effort estimates and stopping points for execution and resource ownership campaigns.
---
# Refactor roadmap: from execution decisions to resource ownership

**24 December 2026 · main `62772c31c`.** Start with speculative provider admission (E), then continuous batching (F). Use Qwen as the first implementation and a different provider or architecture to check each shared rule. A–D below record prior work. E–J are proposals, not changes to the [architecture](../../ARCHITECTURE.md), [scheduler](../../reference/CONCURRENCY2.md) or [speculative execution contract](../../reference/SPECDEC2.md).

## Next campaigns

| Order | Decision to make local | Evidence that the change worked |
| --- | --- | --- |
| E. Provider contracts (remaining C) | Can this provider honor this request at this width? | A new control needs no parallel edits to routing, batching and reporting. |
| F. Continuous batching (remaining D) | Which ready rows can execute together now? | A late arrival, split or cancellation changes the plan without changing a peer's intent or losing work. |
| G. Speculative transactions | What changed, what did the client see and what can run next? | The next token and recovery action follow from a recorded outcome, including when undo fails. |
| H. Resident state (remaining B) | Where are the current rows and who may write or release them? | A new execution path need not know how to collect deferred writes. |
| I. Generator composition | Which parts of a request belong to the engine, family and execution schedule? | A second model can reuse a rule without inheriting Qwen state. |
| J. Large-module review | Where else does one change need several independent decisions? | Each reviewed area has a specific extraction, a reason to keep it together or a named unanswered question. |

Start J's survey alongside E. Use F's workload trace to prioritize G versus H. Profile the packed-slot performance question separately from changing ownership. Re-estimate each phase after tracing its first change; the A–D hours below do not forecast this work.

### Why review before another failure?

Across `08e459d71..62772c31c`, `server/api.py` went from 19,539 to 972 lines (`git show REV:hipengine/server/api.py | wc -l`), while `git diff --numstat` across `hipengine/server/` shows **1,453 net lines added**. The useful result was that one owner could settle a response even after generation succeeded and formatting failed. The [post-mortem](EXECUTION-DECISION-POSTMORTEM.md) counts 40 fix commits in its narrower range, not 40 independent incidents or proof that extraction caused every discovery.

For each campaign, pick a real maintenance change and trace it before and after. Record which modules decide, which merely transport the result, and which tests observe the handoff. Challenge the current code before moving it. A repeated decision or an untestable transition warrants investigation even without a reported bug. Land reproduced fixes separately. A smaller file with the same callers reconstructing the same answer fails this test.

### E. One provider contract, distinct decisions

Two fixes had to align adaptive draft reservation and admission (`70ed98d8c`, `72467c484`). DFlash2 needed request limits (`b1f6920ee`); EAGLE-4 and DSpine needed to refuse ignored controls (`4d74fc779`). These are fixed cases to replay, not outstanding bugs.

1. **Map the existing paths first.** In `generation/engine_loop.py:submit_speculative_many_detailed`, trace staged, bounded child and whole-request submissions. Compare native dense and MoE multi-token prediction (MTP), PARO, DFlash2, EAGLE-4, DSpine and a non-Qwen provider such as Gemma. Record who declares, checks, reserves, executes and reports each control. Include direct generation and HTTP. Mark unsupported combinations explicitly.
2. **Make selection and verification testable.** For [R0537 and R0538](../../REFACTOR.md), share Qwen GGUF token selection, finish details and sampler reporting between ordinary decoding and `TargetControl`. Have verification publish a block-scoped logits view. Reject stale access after reuse; test two rows with the same winning token but different distributions. Check sampled tokens against the same-seed ordinary path on GPU, and exercise sampled and tool calls through serving.
3. **Derive admission from declared facts.** Reconcile `speculative/registry.py:SpeculativeProviderCapabilities`, provider `capabilities()` dictionaries and `speculative/frontier.py:SpeculativeCapability`. Keep provider facts, resolved target capability, per-group `SpecRequestPlan` and actual execution distinct. Declare supported controls, prompt/context limits and maximum draft depth once. Derive the reservation from the deepest admitted chain including verifier overhead. Replan at realized width; never cache a singleton decision as group permission. Keep draft arithmetic and hidden-state alignment in adapters.
4. **Prove locality.** Add a fixture control and a provider using an existing execution mode. Unknown controls must not silently disappear. Test limits below, at, above and away from the boundary; assert automatic fallback and reason versus named refusal, actual draft depth and resources reserved. Start with `test_unit_specdec2_cross_model_contracts.py`, `test_unit_qwen35_dflash2_cycle.py` and `test_unit_feature_draft_cycles.py`. No provider-name switch in the scheduler.

Retire whole-request compatibility (R0188) or prompt replay (R0190) only if all consumers migrate and their [ledger checks](../../REFACTOR.md) pass. Otherwise retain the path and name remaining callers. Neither removal blocks E.

### F. Continuous batching from arrival to retirement

Trace a short request arriving behind a long prefill while a plain row and a speculative row decode. Repeat with one cancellation, a width refusal, an early finish and a replacement row. Capture request IDs, slot IDs, readiness, reservations, group membership, actual execution and terminal events at each step. Compare direct and served traffic.

| Boundary to inspect | Proposed division of responsibility |
| --- | --- |
| `server/batcher.py` → `generation/engine_service.py` | HTTP grouping and backpressure must not decide device eligibility. Follow a queue reservation until start or withdrawal. |
| `generation/batch_scheduler.py:next_decode_work` → `generation/engine_loop.py` | Scheduler owns ready rows and slot identity. Trace how partitioning, `_compatible_speculative_subset` and `_run_split_refused_group` turn them into executable groups. |
| Engine → physical runner | Plan each group against E's current limits. The runner confirms resource availability and reports writes; a refused group cannot silently change unrelated rows. |
| Result → scheduler → stream | Commit once per row, preserve per-row reasons and allow refill without losing pending output. Keep client delivery separate from device completion. |

First replay the trace against today's scheduler. Compare extracting a planning function from the loop with retaining the existing split if it already has one decision owner. Do not introduce a parallel speculative scheduler. Require bounded progress under repeated arrivals, no lost queue places, no duplicate or skipped tokens, and no cross-request text. Exercise `test_integration_generation_batch_scheduler.py`, `test_integration_specdec2_engine_service.py` and `test_live_gguf_mixed_decode_groups.py`. Verify overlap and actual drafting, not just successful responses.

**Separate performance experiment.** [B's measurements](#what-it-costs) compare different groupings; they do not attribute the gap to copying. On the fixed baseline compare one group of four, two alternating pairs and serial pairs with matched requests. Measure state imports/writebacks, graph capture/replay, queue wait, time to first token, inter-token latency, throughput and peak memory. If switching dominates, compare merging compatible rows with a second workspace and with keeping the current design. Charge the second workspace against context capacity. Reject gains from starvation, reduced work or silent fallback. Never use the corrupt pre-fix path as a speed baseline.

### G. Speculative commit and recovery

Follow one accepted prefix through `speculative/transaction.py`, `generation/qwen35_gguf_mtp2.py:recover_cycle_failure`, the shared failure policy and scheduler publication. Compare GGUF MoE and PARO. Extend the existing transaction outcome where needed: affected rows, physical writes, remaining undo, committed sampler draws and published prefix. The executor knows writes; the scheduler knows publication. Neither can infer the other from a cursor or exception.

Fail before submission, after a write, during undo and after partial publication. Check a surviving peer, next random draw, next ordinary token and service health. Use `test_unit_uncertain_target_commit.py` and `test_unit_mtp_sampled_concurrency.py`. Recovery must establish [completion and safe reclamation](../../reference/EXECUTION-OWNERSHIP.md) or stop. Keep restoration mechanics local to the adapter.

### H. Resident state, cache and graph lifetime

`8221e5ce7` established `PackedSlots`; `3b6b8f5ed` still had to teach several scalar entries to collect results. Trace each use of `_use_own_state`, `_flush_packed_decode_before` and direct deferred-state checks. Distinguish reading one's own rows from taking over shared storage. Move repeated transition rules to the [existing owners](../../reference/QWEN-GGUF-RUNTIME.md); do not add an unconditional synchronization.

Then follow a retained prefix through checkpoint restore, copy-on-write, slot reuse and graph invalidation. Observe actual addresses, writable ranges and frees. Fail allocation and upload separately; close a borrower and run its sibling. Verify no shared prefix write, stale capture or extra copy on the unchanged path. Start with B's tests below. Compare PARO before sharing anything beyond the lifetime rule.

### I. Make generation an orchestration layer

Trace the same seeded request through direct, streaming and resident paths in `generation/qwen35_gguf.py`. Separate construction and capacity decisions, session acquisition, preparation, execution and result assembly where changes repeat. Reuse E's selection and G's publication outcome. Compare Qwen dense and MoE, then a different family such as Gemma or NemoChonk. Test a preparation failure and a failure after generation. A new family must not have to implement Qwen's recurrent state, draft alignment or numerical schedules to reuse lifecycle handling.

### J. Review large modules across the engine

At `62772c31c`, counting tracked files with `git ls-files 'hipengine/*.py' 'hipengine/*.hip'` and physical lines per file:

| Source | Total | At least 1,000 lines | At least 2,000 | At least 5,000 |
| --- | ---: | ---: | ---: | ---: |
| Python | 864 | 127 | 48 | 13 |
| HIP | 171 | 54 | 27 | 7 |

These are screening counts, not findings. Review the largest first, then the remaining thousand-line modules by subsystem. For each, sample a recent change, identify repeated decisions and failure boundaries, and record the disposition with a source or test. Prioritize shared mutable state over long tables. Examples from Python top-level class spans (`ast` end line minus start plus one):

- `Qwen35GGUFResidentSession` (17,711), `Qwen35ParoResidentSession` (13,333) and `Qwen35ParoDecodeState` (9,999): compare how state becomes authoritative, borrowed or invalid. Feed H.
- `Qwen35GGUFResidentModelRunner` (7,035) and `Qwen35GGUFMTP2Adapter` (6,557): trace planning, execution and publication across F, G and I.
- Review `runtime/qwen4_exp_runner.py`, `runtime/nemochonk_device.py` and `runtime/laguna_gguf_runner.py` for independent family constraints before proposing shared code. Record unavailable checkpoints as verification gaps, not architecture conclusions.
- Review `runtime/gguf_linear.py`, Laguna attention, paged attention, linear attention and quantized kernel families separately. Look for duplicated selection, launch bounds and build ownership. A long collection of distinct kernels may need no change. Preserve the four-axis registry, `KVLiveSpans` and numerical schedules.

## Prior campaigns A–D

The original estimates and source spans below are from the planning snapshot at `a521ab2a2`. The E–J order above supersedes the earlier deferrals.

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

## Original A–D effort and order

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

Stop when the next change is local and the relevant failure and performance checks hold. Review unclear handoffs proactively. Expand implementation only where the review shows a repeated decision, untestable transition, concrete defect or measured bottleneck. Preserve `KVLiveSpans`, the four-axis registry and model-specific numerical schedules. File size alone does not justify a rewrite.
