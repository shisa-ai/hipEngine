---
status: current
owns: Sequence, scope, effort estimates and stopping points for execution and resource ownership campaigns.
---
# Refactor roadmap: from execution decisions to resource ownership

**24 December 2026 · Planning snapshot at `a521ab2a2`.** Finish the server request lifecycle first. Then give the Qwen resident session a separate campaign. Together they could take roughly as much work as the execution-decision campaign to date. Reassess the adapters and scheduler after those changes, when we know which responsibilities still cross boundaries.

The server and runtime face different versions of the same problem. A generator can finish while the HTTP response still fails. A device kernel can finish while the result still needs to be published or discarded. In each case, find the component that knows the outcome and give it responsibility for the transition.

## Campaign records

- [Execution decisions: plan and review procedure](EXECUTION-DECISION-REFACTOR.md) — the original work order, baseline checks and rollback criteria.
- [Execution decisions: post-mortem](EXECUTION-DECISION-POSTMORTEM.md) — what became easier to change, defects found and regression lessons.

Keep new plans and post-mortems for this series here. Link them above when work starts. Keep current subsystem contracts in [Architecture](../../ARCHITECTURE.md) and its references, and individual removal conditions in the [cleanup ledger](../../REFACTOR.md). This roadmap records priorities, not new execution rules.

## Effort and order

| Proposed campaign | Relative effort | Projected elapsed time | Main uncertainty |
| --- | ---: | ---: | --- |
| A. Server lifecycle and orchestration | 0.20–0.35× | 6–10 h | Failures after generation and before delivery |
| B. Qwen resident-session ownership | 0.45–0.85× | 13–25 h | Device lifetimes, replay and performance validation |
| C. Generation and speculative adapters | 0.25–0.50× | 7–15 h | Which paths genuinely share execution semantics |
| D. Shared engine and scheduling | 0.15–0.30× | 4–9 h | Cancellation races and publication across queues |
| **A + B, then reassess** | **0.65–1.20×** | **19–35 h** | |
| **A through D if all are justified** | **1.05–2.00×** | **31–59 h** | |

**What 1× means.** On `zbook`, the branch range `b019a18a4..a521ab2a2` contained 87 commits: 50 fixes, 11 refactors, 12 tests, 11 documentation changes and 3 features by subject prefix. The net diff under `hipengine/` touched 79 files, with 19,347 lines added and 17,556 removed. The earliest and latest author timestamps were 29.4 hours apart. Reproduce with:

```sh
range=b019a18a4..a521ab2a2
git log --format='%at %s' "$range" | sort -n
git diff --shortstat "$range" -- hipengine/
git log --format= --name-only "$range" -- hipengine/ | sort | uniq -c | sort -rn | head
```

The ratios are engineering estimates. The hours multiply each range by the timestamp span, rounded after summing. That span includes parallel work, review, validation and idle time. It measures neither labor nor compute cost. The projections assume comparable staffing and GPU access, no new algorithms and no change to the numerical schedules. Budget for defects uncovered during extraction; commit counts alone cannot tell us what fraction of time went into fixes. Refresh each estimate against a new baseline before starting it.

## A. Finish the server lifecycle

At the snapshot, `server/api.py` had changed in 31 commits. Its `create_app()` still spanned 5,262 lines, including 837 for `eager_load_model()` and separate single- and multiple-choice chat stream handlers. The reason to extract them is that a change to one request outcome still reaches several handlers.

1. Give one request-scoped owner the deadline, cancellation, terminal accounting and cleanup. Keep engine work counters separate from client outcomes.
2. Separate buffered submission and result collection from response construction. Carry original intent, admission and what actually ran separately. A client asking explicitly for speculation gets that execution or a named refusal.
3. Share completion and failure handling across native and buffered streams. Leave reasoning, tools and endpoint-specific formatting with their respective formatters.
4. Extract model loading, smoke checks and readiness. Leave application construction responsible for wiring and registering routes and hooks.

**Done when:** a failure after successful generation produces one failed request, not a success and a failure. Exercise buffered and streaming responses, single and multiple choices, cancellation, deadlines and failures before and after headers. Compare the live HTTP surface with the pinned baseline, including the route actually used.

## B. Give resident state transitions explicit owners

`runtime/qwen35_gguf_runner.py` spanned 37,153 lines; `Qwen35GGUFResidentSession` alone spanned 17,746. The [runtime boundary map](../../reference/QWEN-GGUF-RUNTIME.md) already separates storage, planning, layer execution and diagnostics. Keep those owners. Focus on who may change the state and when.

| Sequence | Question the next change should answer locally | Regression to exercise |
| --- | --- | --- |
| Root and slot lifetimes | Who allocates, lends, replaces and releases each buffer? | Close borrowed slots in different orders; fail a replacement upload before publication. |
| Packed decode | Who binds rows, advances positions and publishes or discards pending writes? | Flush after a layout change without rewriting shared prefixes. |
| Verification | Which state is provisional, committed or already visible? | Inject failures on both sides of acceptance and publication; check for lost or repeated tokens. |
| Prefill | Which preparation and completion rules are common to the different schedules? | Compare cold, reused and gapped layouts, including interrupted and resumed work. |
| Graph replay | What invalidates captured pointers before storage changes? | Grow or replace a workspace, then exercise replay and teardown. |

Inventory these lifetimes in parallel with A. Use one implementation owner for the session, with independent review and GPU validation. Moving methods into mixins that share the same mutable attributes would leave the original problem intact.

**Done when:** each transition has an identifiable owner, a failure path and a test. Check scalar and packed execution across widths, prefix reuse, speculation and replay through the production entry point. Compare allocation behavior, memory use, throughput and latency on the same host. Extra synchronization or copies can erase the value of an otherwise clean extraction.

## C. Simplify model and speculative adapters if duplication remains

The Qwen bring-up generator and resident model runner in `generation/qwen35_gguf.py` spanned 5,631 and 7,041 lines respectively. `generation/qwen35_gguf_mtp2.py` changed in 15 commits. After B, trace one request through direct, scheduled and packed generation before extracting anything shared.

Separate construction and capacity planning from execution. Share preparation, publication and failure handling where the contracts match. Keep draft arithmetic, hidden-state alignment and model-specific state restoration with the adapter. Trace compatibility callers before removing a path.

**Done when:** changing a shared acceptance or recovery rule no longer requires parallel policy edits across single, batch, dense and mixture-of-experts paths. Validate the relevant variants independently; shared policy does not imply identical kernels.

## D. Revisit the shared generation engine only for remaining gaps

Trace submission through `generation/engine_service.py`, `generation/engine_loop.py` and `generation/batch_scheduler.py`. Distinguish selection, state mutation, scheduler commit, output publication and client delivery. Preserve the distinction between HTTP backpressure and device admission.

**Done when:** cancellation at each boundary retires a request once, published tokens survive recovery, and request-local failures do not unnecessarily close the service. Use the [failure containment contract](../../reference/EXECUTION-OWNERSHIP.md) to check which failures really do require shutdown. If A–C already establish these properties, skip D.

## Evidence and stopping rule

Source spans above count the definition line through the last body line (`ast` on `git show a521ab2a2:hipengine/<path>`). Use `scripts/code_graph.py impact`, `fields` and `state` to choose what to inspect. A short list does not establish safety.

For each extraction, pin the revision, model, host and route. Reproduce defects first and land their fixes separately. Exercise `hipengine.LLM.generate()` or `hipengine serve` and check the selected route and fallback reason. Follow [Testing](../../TESTING.md), [Benchmarking](../../BENCHMARK.md) and the [production quality gate](../../EXECUTION-PROFILES.md#4-the-production-quality-gate). Require identity for explicitly exact comparisons; do not use it as the general quality criterion across arithmetic variants.

Stop when the next change is local and the relevant failure and performance checks hold. Open a separate campaign for cache retention, dispatch planning or cross-model consolidation only when a concrete defect, repeated implementation cost or measured bottleneck warrants it. Preserve `KVLiveSpans`, the four-axis registry and model-specific numerical schedules. File size alone does not justify a rewrite.
