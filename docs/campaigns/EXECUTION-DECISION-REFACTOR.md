---
status: current
owns: Review proposal, regression-readiness criteria and migration order for making execution decisions traceable in Qwen GGUF prefill and server sampling.
---
# Refactor campaign: who decides what runs?

**2026-12-22 · Draft for review. No migration approved.** Source observations
are pinned to `8be87cd67`. The cache investigation and serving work are still
moving. Refresh the affected observations before proposing a code change.

**Recommendation:** Start with one decision: how a Qwen hybrid GGUF prefill
batch chooses packed versus slot-local full attention. Make its inputs,
exceptions and consequences testable together. Use the server's handling of
reasoning during speculative decoding as a second, independent case. Do not
start by splitting files or designing an engine-wide planner.

**Before any major refactor or migration, the lead and reviewers must be
satisfied that the area's tests would detect regressions.** This is a separate
[readiness decision](#regression-readiness-before-migration) for each area,
not a one-time campaign approval. Neither area has passed it.

A reviewer should be able to answer three questions from the code and a real
request record, without building a custom launcher:

1. Who owns this decision, and who can change it later?
2. Which other choices, resources and correctness guarantees depend on it?
3. What actually ran, and why did it differ from another request?

## What prompted this proposal

The [architecture map](../ARCHITECTURE.md) already separates request lifetime,
KV storage, model execution and kernel selection. The [October cleanup](MAIN-PATH-ARCHITECTURE-CLEANUP.md)
addressed construction, admission refusal and speculative upload lifetime.
This proposal concerns **decisions that cross those boundaries**. It does not
reopen that cleanup or replace the [refactor backlog](../REFACTOR.md).

At the pinned revision, `hipengine/runtime/qwen35_gguf_runner.py` has 36,325
lines. `_prefill_batch_native_single_slab` alone spans 775 lines and contains
63 `if` statements. `hipengine/server/api.py` has 19,035 lines. These are
source counts, not quality scores: count `git show 8be87cd67:<path>` lines
and Python `ast.If` nodes under the named function, including `elif`. The
reason to start here is that we can trace specific failures to interacting
decisions, not that a file crossed a size limit.

### Case A: a cache miss can still change the result

On gfx1151, `hipengine serve` at `b48d0b16b`, Qwen3.6-35B-A3B UD-Q4_K_M,
greedy, `max_tokens=8192`: the initial default and explicit `high` runs differed
on all five generated-token hashes. Repeating default after `high` matched
`high` on all five. The rate-limiter prompt diverged at token zero. The
transition followed the fifth distinct completed source in the observed radix
sequence. The affected request reported `prompt_too_short`, not a prefix hit.
With `--prefix-cache off` the sequence did not switch. Reasoning-off probes
also showed a first-token logprob change with the large reservation, but not
with `max_tokens=24`.

See the [replay, trigger tests and logprobs](../../benchmarks/results/2026-12-22-gfx1151-qwen36-history-determinism.json)
and [P1 handoff](../../worklog/entries/20261221T225432.343086Z-lhl-qwen36-prefix-cache-history-determinism-a64f8f.md).
Five entries is a reproducer, not an allocator rule.

**Follow-up report, not yet verified against a landed trace:** eviction freed
pages 16–25. A 33-page reservation then occupied 16–25 and 30–52. The other
investigator observed `gapped_slot_local_gather` and the first divergence at
layer 3, where the gapped run used `wmma_flash` and the contiguous run used
`native`. Disabling WMMA alone reportedly left a logprob difference. The
unconditional slot-local override is a suspect. Do not infer a final cause,
rule out stale state, or declare either kernel correct from their pairwise
error. The P1 investigation owns that conclusion and any behavior fix.

**What the source establishes.** In `hipengine/runtime/qwen35_gguf_runner.py`
at `8be87cd67`:

| Decision or effect | Where to inspect | Why the next reader needs it |
| --- | --- | --- |
| Request a slab execution mode | `_prefill_batch_native_impl`, calls at 23255 and 23340 | Both callers pass a choice derived from eligible or forced AOTriton slots. Reading only the default helper at 2502 misses this. |
| Determine if a gapped gather is legal | `_gguf_gapped_slot_local_prefill_admitted` at 12945 | A legal addressing method does not by itself establish the preferred arithmetic. |
| Resolve the effective mode | `_prefill_batch_native_single_slab`, 24307–24383 | Retained prefixes, unsupported scatter, admitted gather and direct INT8 can override the initial value. Some branches also clear forced slots. |
| Consume the same boolean | 24408, 24446, 24506, 24807 | `slot_local_full_prefill` affects workspace planes, KV copies in and out, and which attention executor runs. |
| Bind the actual storage | 24535 onward | Per-slot block tables and head-major scratch depend on the live views. A slab-level flag alone cannot tell us which kernel launched. |

The gapped branch also documents a reason to preserve forced AOTriton for
long prompts split below the normal threshold. A mechanical deletion of the
override is not a refactoring plan. Check both the short and chunked callers.

### Case B: a budget also carried the answer boundary

The [reasoning campaign](REASONING-CONTROLS.md) exposed two ways to lose
information between a request and its sampler:

- A template could start inside `<think>` on omission. Grammar and tool
  constraints reinterpreted the raw request instead of using the model-aware
  result (`396ac3dfb`). The parser also needed to know the initial phase
  (`48890ecbc`). An omitted variable and its effective value are distinct.
- JSON-object forcing needed a phase tracker to wait for `</think>`
  (`c44046545`). Relaxing a thinking budget for multi-token prediction (MTP)
  also removed that tracker. On gfx1151, `hipengine serve`, Qwen3.8-27B Q4_K_M,
  the [probe rows](../../benchmarks/results/2026-12-22-gfx1151-reasoning-controls-probes.json)
  show 44/49 correct before `2f6d61039` and 49/49 after. All five misses were
  JSON requests. Compare `qwen38_27b_q4km_{before,after}_mtp_json_fix`.

At the source baseline, trace `hipengine/server/api.py` from
`_render_prepared_chat_prompt_for_request` through `_thinking_budget_sampling_kwargs`,
`_json_object_close_forcing_for_phase` and `_grammar_sampling_spec`. Compare
`_speculative_mtp_route_for_request`, `_engine_speculative_mtp_serving_plan`
and `_mtp_dispatch_sampling` with `hipengine/generation/sampling.py`'s
`relax_thinking_budget_for_mtp`. The latter now protects JSON forcing. Multiple
call sites are not necessarily duplicate policy: admission predicts a route,
whereas dispatch knows the actual group. Test what must survive that transition.

## Regression readiness before migration

Apply this gate **before moving a decision, changing its owner, replacing a
path or migrating its callers**. A series of small moves across one boundary
counts as a migration. Inventory, baseline capture and test-only improvements
can proceed first. Urgent correctness fixes remain separate, with their own
failing regression tests. Rebaseline after they land.

1. **Define the change and its risks.** Pin the baseline, callers, supported
   variants, consumers, shared state and failure paths. List what must remain
   exact, what has a numerical tolerance, and which route and performance
   properties must be preserved. Record exclusions and why they cannot be
   affected. A line or branch coverage report can locate gaps, not clear them.
2. **Map every in-scope risk to a detector.** Name the test node or replay,
   its independent oracle, what it asserts and the route it exercises. Cover
   interactions and failures as well as successful calls. Note mocks, skipped
   GPU tests, unexercised fallbacks and checks that only assert metadata.
3. **Demonstrate that the detectors work.** For each high-risk interaction,
   show a relevant known-bad revision failing or introduce a small reversible
   fault in an isolated checkout. Verify failure for the intended reason and
   a pass on the unchanged good baseline. A test that stays green when the
   tracker disappears or a neighbor's page is read is a gap. Do not commit
   injected faults or turn a known defect into the expected result.
4. **Fill gaps first.** Land missing tests and small oracle fixtures separately
   from production movement. Capture a real `hipengine serve` or
   `hipengine.LLM.generate()` baseline per affected route, including which
   implementation actually ran. Record commands, revision, host, model/quant,
   profile, inputs, schedule, cache state and relevant metrics. Separate
   diagnostic runs from uninstrumented performance measurements.
5. **Review and decide.** A reviewer other than the implementer checks the
   failure evidence and tries to name a plausible undetected regression.
   Record the lead's go/no-go for this scope. An untested critical interaction,
   unexplained baseline failure, missing required hardware run or unreliable
   oracle blocks the affected move. Add coverage or narrow the proposed scope
   and review again. This is a project sequencing rule, never a runtime gate.

Use this record in the area review. Link test and evidence commits rather than
pasting logs. A change in caller set, baseline behavior, route or ownership
reopens the affected rows before continuing.

| Area / baseline / proposed move | Failure mode and invariant | Test or replay + oracle | Bad case fails / baseline passes | Live route + baseline | Gap / next action | Reviewer, lead decision, date |
| --- | --- | --- | --- | --- | --- | --- |
| A · prefill mode | Placement silently changes an otherwise eligible schedule | Candidate checks below | Pending | P1 evidence is diagnostic only | Pin baseline after P1 disposition | Not ready |
| B · sampling handoff | Budget relaxation starts JSON inside reasoning | Candidate checks below | Pending | Historical probes only | Pin final MTP policy | Not ready |

### How to challenge the tests

For example, take B's JSON regression. In an isolated baseline, remove just the
JSON exception in `relax_thinking_budget_for_mtp`. With an open prompt and a
policy that would relax the cap, check that the test catches JSON forcing
before `</think>`. Pair it with a closed prompt where immediate forcing is
correct. Check the realized route: a silent fallback can give a valid answer
without ever exercising the regression. If this experiment passes in both
states, find out whether the fault was unreachable or the assertion was weak.

For A, vary page placement at fixed logical positions, then vary prior page
contents at fixed placement. The first comparison tests selection and addressing;
the second tests isolation. A matching output string alone proves neither.
Use the P1 result to define the expected schedule before freezing a fixture.

### Candidate coverage, not a claim of coverage

| Area | Cases to exercise | What must fail if broken |
| --- | --- | --- |
| A · routing | Contiguous at zero and shifted, gapped, mixed slots; whole and chunked prompts; below/at/above thresholds and an unrelated size | Unexpected executor, dropped forced slot, unreported fallback, incorrect workspace pricing or copy plan. Check the actual launch, not just eligibility. |
| A · state | Hit, miss, retention, eviction, copy-on-write suffix, BF16 and supported INT8 paths; poison unused pages and substitute neighbor contents at fixed geometry | Wrong spans, writes outside ownership, stale reads, changed results under the same schedule, or a leak after denial, cancellation or retry. |
| B · semantics | Omitted, explicit default, off, aliases, conflicting controls; JSON forcing vs grammar vs validation only; tools and plain answers | Wrong rendered prefix, wrong phase, missing constraint, wrong error field, or content leaking across channels. HTTP 200 alone cannot pass. |
| B · dispatch | Cold and warm, ordinary and speculative, budget binding and nonbinding, provider refusal, streamed and buffered output | Actual dispatch differs from reported enforcement, answer reserve lost, silent downgrade, or rollback changes the next request. |

Start A with `tests/test_unit_gguf_gapped_slot_local_prefill.py`,
`tests/test_unit_gguf_packed_verify_layout.py`, `tests/test_unit_gguf_packed_workspace_stability.py`
and `tests/test_live_qwen35_gguf_chunked_prefill.py`. Start B with
`tests/test_integration_server_reasoning_controls.py`,
`tests/test_unit_server_mtp_dispatch_sampling.py` and
`tests/test_integration_server_controlled_speculation.py`. Inspect the assertions;
a matching test name is not evidence that the interaction is covered.

## Proposed work order

| Step | Scope and deliverable | Stop or proceed when |
| --- | --- | --- |
| 0 · Map | For each case, trace one real request and one refusal or fallback from input through release. Record each choice, writer, lifetime, consumers, later overrides, evidence and tests. | Identify the smallest decision whose effects cannot be explained reliably. If existing records suffice, document how to use them and stop there. |
| 1 · Establish readiness | Complete the per-area review above. Start with A after the P1 disposition. B can be inventoried independently while serving policy settles. | No migration without that area's recorded approval. |
| 2 · Explain actual execution | Close demonstrated diagnostic gaps using existing records. Compare two live requests and show the first changed decision and its consumers. | A reviewer can reproduce the explanation without a bespoke launcher. If a test needs new instrumentation before step 1 can close, review it separately as observation-only. |
| 3 · Pilot A | Extract only the slab mode decision and its reasons. Keep resource binding and launch at their current lifetimes. Switch one caller group at a time. | Prove unchanged behavior and cost against the approved baseline. Remove the superseded decision, not the supported fallback. Stop for review. |
| 4 · Consider B | If a gap remains, make phase requirements explicit across route prediction and realized sampling. Keep native rendering, server validation and provider verification with their owners. | Require B's own readiness record and acceptance evidence. Do not assume A's solution transfers. |
| 5 · Decide whether to expand | Review the pilot's benefit. Candidates include speculative transactions, PARO, other family runners and shared linear dispatch. | Require a concrete incident or duplicate decision, compatible consumers and a fresh readiness review. No repository-wide file split. |

### What the pilot would change

Keep the [Qwen runtime ownership](../PLAN.md#qwen-hybrid-gguf-runtime-ownership)
intact. First try a pure, local decision function over explicit inputs. A
small immutable result is useful only if it replaces implicit coupling.

- **Inputs:** requested slab mode and forced slots, logical geometry, retained
  prefix requirements, per-slot placement, supported addressing methods and
  resource limits. Distinguish a required constraint from a preference.
- **Result:** effective executor, per-slot addressing needs, forced slots
  preserved or rejected, workspace/copy requirements and the reason for any
  change. If placement rules out a kernel, identify the specific capability
  or resource constraint. Do not promise identical arithmetic across different
  valid schedules.
- **Consumers:** the session binds the actual views, checks resources and
  owns refusal, publication and release. Keep live spans, pointers, leases and
  graph lifetimes out of a reusable policy result. Never cache a stale admission
  across a pool change. Keep the four-axis registry and `KVLiveSpans` interface.

Reuse the [existing scratch and storage plans](../reference/QWEN-GGUF-RUNTIME.md)
for sizing and allocation. Do not move kernel policy into the scratch planner,
add a scheduler, or invent a generic runner. A later module split is justified
only when callers can use explicit inputs without importing the old owner's
mutable internals.

### What an explanation must show

Start with `last_packed_prefill_plan`, existing capture/timing facilities,
`route_decision` and sampler telemetry. Determine what each records versus
what it merely predicts. Compare at the right lifetime: request, slab, slot,
layer or speculative step. Do not attribute a shared runner's last record to
the wrong concurrent request.

For A, hold prompt, profile and reservation constant. Show placement, requested
and effective executor, reason, actual attention implementation and first
changed operation, or explicitly mark it unknown. For B, show the rendered
initial phase, required enforcement, proposed and realized route, provider
capability, tracker and fallback reason. Distinguish a rejected request from
an admitted request that executed differently.

Prefer a small diff over existing diagnostic artifacts to a permanent trace
stream. Keep prompts, outputs, raw pointers and per-token synchronization out
of default diagnostics. No new public API, environment switch or hot-loop
allocation is assumed.

## Acceptance and rollback

- Re-run the approved detectors and the applicable [testing tiers](../TESTING.md#6-validation-tiers),
  including the public route. Rerun the same tests against both sides of the
  move; do not update expected values just to match the candidate. Compare
  with the pinned baseline using the same
  artifact, schedule and inputs. Confirm actual kernel or sampler choices,
  refusal reasons, state isolation and teardown. Explain every difference.
- For a behavior-preserving move, keep same-schedule determinism and exact
  ownership. A change to arithmetic, default routing or API behavior belongs
  in a separate decision and commit. Apply [execution profiles §4](../EXECUTION-PROFILES.md#4-the-production-quality-gate)
  where applicable, including the float64 operator oracle for kernel changes.
- Predeclare the comparison and acceptable variation from baseline repeats.
  Measure the affected phase and end-to-end cost: prefill and time to first
  token, decode throughput, memory and cache reuse as applicable. Follow the
  [optimization protocol](../OPTIMIZATION.md). Never accept a speedup from an
  unintended fallback, missing constraint or changed workload.
- Keep each move independently reversible. On unexplained divergence, a missed
  detector or a regression outside the agreed bounds, stop the migration and
  revert the isolated move. Retain useful regression tests. Do not mask the
  problem with a permanent second path or disabled optimization.
- Close the pilot only when another reviewer can answer the three opening
  questions for both a normal and an exceptional route. Record which implicit
  override or duplicated policy disappeared, what remains, and whether the
  next area warrants work. File size and test counts are not exit criteria.

## Review requested

Please cite a production caller, counterexample or missing test with each
objection. For each decision, record **accept / revise / defer**, the reason,
owner and next check. Leave unresolved items open for the lead.

| Decision | Question for reviewers | Status |
| --- | --- | --- |
| Scope | Is the slab mode the smallest useful first change, or would better diagnostics and tests alone address the problem? | Open |
| Ownership | Which decisions must remain late because live views, neighboring rows or resource availability can change? | Open |
| Test readiness | Which realistic fault would still pass the proposed checks? Which live routes, shapes and failure cases must be demonstrated before each move? | Open |
| Observability | Can current records explain predicted versus actual behavior under concurrency? What is the minimum missing evidence? | Open |
| Cost and rollout | Which workloads and resource limits must remain unchanged, and what comparison would stop the migration? | Open |
