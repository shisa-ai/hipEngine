---
status: closed
owns: Locality, runtime diagnostics, work order and regression readiness for refactoring execution decisions without losing production speed or quality.
---
# Refactor campaign: keep changes local, keep the speed

For the outcome, defect inventory and regression lessons, see the [campaign post-mortem](EXECUTION-DECISION-POSTMORTEM.md).

**2026-12-22 · Campaign plan, closed 2026-12-24.** Kept for its review procedure.
Current work is in the [refactor roadmap](README.md).
Source examples use `6008e787d` unless noted. Refresh each baseline when work
starts, especially where the server and prefix-cache investigations overlap.

**Minimize what someone must know to make a correct change.** A developer
changing an eviction policy should not have to discover which attention kernel
assumes a particular page order. A developer changing budget enforcement should
not have to find a response formatter that independently predicts the outcome.

## Priorities, in order

1. **Production speed and output quality.** Keep a measured win even when it
   needs a deliberate crossing. Make the dependency visible. Locality is a
   preference, never a reason to withhold a working optimization.
2. **Change locality.** Among equally good implementations, prefer the one
   whose internals can change without edits elsewhere. Give each decision one
   owner, so consumers don't have to reconstruct it from distant state.
3. **Discoverability.** Keep related decisions, assumptions and tests easy to
   find. Moving code helps only if it reduces what a reader has to chase.

A decision can have several stages. The request owns intent, dispatch knows the
realized group, and execution knows what ran. Resolve each fact **once when its
inputs are valid**, not all at request entry. If a later stage can override a
choice, name that stage, its inputs and the reason. The same rule applies to two
functions in one file and to two subsystems in different directories.

## What surprised us

| Change | Distant effect | What the boundary needs to say |
| --- | --- | --- |
| A native template ended inside `<think>` | Qwen3.x returned reasoning as answer text until `48890ecbc` | Rendering establishes the parser's initial phase, including on omission. |
| Relaxing a thinking budget for multi-token prediction (MTP) | JSON forcing began inside reasoning. In the [Qwen3.8-27B Q4_K_M server probes](../../../benchmarks/results/2026-12-22-gfx1151-reasoning-controls-probes.json) on gfx1151, all five misses were JSON: 44/49 correct before `2f6d61039`, 49/49 after. | The cap can be optional while the phase tracker is required. |
| Keeping that tracker during dispatch | Response metadata still said `prompt_hint_only` when a hard close fired. See the [server pilot](#1a-server-policy-and-effective-enforcement). | Report what dispatch retained, separately from the policy name. |
| Adding a shared no-Markdown instruction for Gemma | On [one Qwen4 JSON request](../REASONING-CONTROLS.md#qwen4-35b-a3b) on gfx1151, `grammar_greedy` gave the same answer but 82 → 210 completion tokens after `8be87cd67`. | A shared prompt is behavioral policy. Check callers with and without grammar enforcement. One prompt is not a general speed result. |
| Tying JSON admission to reasoning state | [Inkling 2 Mini](../REASONING-CONTROLS.md#inkling-2-mini-probes) accepted JSON with thinking on but rejected it with thinking off before its native grammar landed. | Declare what the generator can enforce separately from which channel is open. |
| Retaining earlier radix-cache entries | On gfx1151, [Qwen3.6 UD-Q4_K_M server replay](../../../benchmarks/results/2026-12-22-gfx1151-qwen36-history-determinism.json) showed a change even on a cache miss. Initial default differed from `high` on all five token hashes; repeated default matched `high` on all five. | Separate placement facts from the attention schedule. The P1 investigation owns the cause and fix. |

A private-name scan would miss the shared prompt and the misleading metadata.
The one-off scan recorded in `840f178e3` estimated about 724 private
attribute uses in 56 files at `5275361a1`. Its name matcher is not in the
repo. Use those estimates only to find callers. Rank work by observed failure,
cost of change and number of independent consumers, not line counts or access
counts.

## Which dependencies to mark

| Kind | Treatment |
| --- | --- |
| Normal contract | Use it directly. Attention reading declared `KVLiveSpans` fields needs no comment. |
| Deliberate exception | Give the fast path a named owner. Mark the extra assumption where the consumer relies on it; preserve supported fallbacks. |
| Hidden dependency | First write a test that exposes it. Move the fact into the owner's result or remove the assumption. A comment alone does not fix duplicated policy. |

For exceptional crossings, name **consumer, owner, assumption and consequence**.
For example, at a direct-view fast path:

```python
# Crosses: attention -> KV placement. Direct view requires contiguous BF16
# rows. For gaps, gather before using this kernel or select a legal fallback.
```

Search with `git grep -n 'Crosses:' -- hipengine`. This finds annotated
exceptions only. Check actual readers and writers when changing a contract.
Keep the comment beside the dependency, link a non-obvious test if useful, and
remove it when the exception disappears. Do not maintain a second registry.

Prefer a small typed result, a docstring and tests. State what consumers rely
on: values and geometry, ownership and lifetime, ordering and side effects,
failure and rollback, resource limits, numerical schedule, shared policy or
reported outcome, as applicable. A broken assumption should fail a type check,
a boundary check or a focused test. Keep the [existing owners](../../ARCHITECTURE.md#subsystem-map),
four-axis registry, `KVLiveSpans` and unfused fallbacks. No universal planner.

## Explain what ran

For decisions that affect output, route or cost, a reviewer comparing two
requests should be able to locate the first differing decision **without a
custom launcher**. Start from `route_decision`, sampler and finish telemetry,
`last_packed_prefill_plan` and the existing capture tools. Check what they
actually measure before adding anything.

| Question | Server example | Prefill example |
| --- | --- | --- |
| What was requested? | `auto`, `hint` or `hard`; explicit cap or default | Logical positions, split, executor preference, forced slots |
| What did the owner decide? | Loaded provider capability and resolved policy | Placement, eligible executors and selected slab mode |
| What ran? | Dispatched cap and tracker, verified route, actual close if any | Actual attention kernel and addressing per affected slot/layer |
| Why the difference? | JSON needs the tracker, provider refusal or group fallback | Gapped pages, unsupported gather or resource limit |

For example, the record should explain why a `hint` request retained a
budget and forced a close: JSON-object forcing needed the tracker. A reader
should not need to consult the formatter to guess what the sampler did.

Use the correct request, batch, slot and step. A shared runner's last record
is not proof for a concurrent request. Mark an unobserved fact unknown rather
than infer it from intent. Prefer a comparison of existing artifacts over a
permanent trace stream. No prompt or output logging by default, raw pointers,
new flags or extra work per token, layer or launch for this campaign.

## Work order

**0 · Map one boundary at a time.** Trace a successful request and a refusal or
fallback through release. Identify the decision owner, consumers, later writers,
unchecked assumptions and affected tests. Start at the server; no full-engine
inventory first. Trial `Crosses:` on one deliberate fast path, such as a fused
kernel or a captured decode graph; the server has few of those. Review the
convention before adding it to [Where to put a change](../../ARCHITECTURE.md#where-to-put-a-change).

### 1A. Server policy and effective enforcement

Coordinate with the active serving work first. In `hipengine/server/api.py`,
`_request_speculative_mtp_thinking` has 12 direct call sites at the baseline
(counted with Python's `ast` module, not calls per request). Instead of caching
a string early, trace the policy through `_group_key`, `_mtp_dispatch_sampling` and
`_mtp_response_summary`. Resolve `auto` against the loaded provider, preserve
explicit intent, keep incompatible requests out of the same group and report
the effective enforcement from dispatch. A retained cap need not have fired.

**Regression to land separately before moving code.** In the CPU HTTP fixture
`tests/test_integration_server_controlled_speculation.py`, use `setup` with
`ab</think>{"x":7}`, greedy, `max_tokens=80`, `enable_thinking=true`,
`hard_think_cap=2`, `min_answer_tokens=7` and explicit MTP `thinking=hint`.
Check `prove_mtp`, the dispatched parameters, finish details and metadata in
both buffered and streamed chat. Observed at `6008e787d` with the resident
stand-in, not GPU inference:

| `response_format` | Dispatched cap | Forced close | Reported `thinking_controls` |
| --- | --- | --- | --- |
| Omitted | None | No | `prompt_hint_only` |
| `json_object` | 2 | Yes | `prompt_hint_only` |
| `json_schema` with root `type: object` | 2 | Yes | `prompt_hint_only` |

Report three outcomes: **relaxed, preserved or not applicable**. In the same
fixture at `61c97a663`, explicit `hard` with no budget in the request reports
`hard_controls_preserved`, though there was nothing to preserve. `auto` resolves
to `hard` for a provider that verifies budgets, so ordinary non-thinking MTP
requests there probably report it too; that case was not run. `thinking_controls`
is a public field with two documented values. The fix must also update
[API.md](../../API.md), `scripts/gguf_mtp_api_gate.py`,
`scripts/qwen4exp_thinking_http_gate.py` and the tests that assert it.

`relax_thinking_budget_for_mtp` in `hipengine/generation/sampling.py` preserves
an active budget for JSON-object forcing. The summary infers enforcement from
`hint` alone. The fixture's `const`-only schema did **not** trigger forcing;
assert the precondition. Pair this with a test that fails if the JSON
exception is removed and forcing starts inside reasoning. Check the
[API contract](../../API.md), cold and warm providers, ordinary and
speculative routes, binding and nonbinding caps, and actual fallback before
approving a migration. Fix the metadata separately and rebaseline before
moving responsibility for the decision.

### 1B. Server streaming lifecycle

Treat this as a separate migration. Compare `stream_completion_one` and
`stream_chat_completion` for common locking, submission, cancellation, error
handling, accounting and cleanup. Extract only shared behavior. Chat owns role
events, reasoning splitting, tool parsing and structured validation. Preserve
each endpoint's logprobs, first event, partial usage and terminal ordering.
Vary chunk boundaries and disconnect points. Compare live and buffered output,
including failures after partial delivery. If sharing needs a callback or mode
switch for every difference, keep the handlers separate.

### 2. KV placement and prefix reuse

Map and test now; wait for the [P1 disposition](../REASONING-CONTROLS.md#qwen36-history-dependent-output)
before moving affected code. At the baseline, trace `_prefill_batch_native_impl`
into `_prefill_batch_native_single_slab` in `hipengine/runtime/qwen35_gguf_runner.py`.
At lines 24307–24383, a caller's slot-local preference can
be overridden by retained prefixes, scatter/gather support or direct INT8.
That choice affects workspace planes, KV copies and the attention executor.

The KV owner should expose valid placement and lifetime facts. Execution owns
the compatible schedule, not a second interpretation of allocator internals.
Preserve long-prompt forced slots across short chunks. Vary placement at fixed
logical positions, then prior contents at fixed placement. The first challenges
selection and addressing; the second challenges isolation. Include mixed slots,
retained prefixes and copy-on-write suffixes. Check actual launches. Do not
turn a suspected P1 mechanism into an expected test result.

### 3–5. Expand only where justified

3. **Qwen session state.** Start with verification. Trace every writer through
   prepare, commit, rollback and teardown. Give each transition one owner;
   don't relocate borrowed views or resource lifetimes merely to reduce size.
4. **Speculation adapters.** Inspect `hipengine/generation/qwen35_gguf_mtp2.py`
   and its [transaction boundaries](../../reference/SPECDEC2.md). Test rejection
   and cancellation against committed target, provider and sampling state.
5. **Remaining subsystems and model families.** All are in scope. Reassess
   after each pilot. Stop if tests and diagnostics already make the change
   local. Share only when real consumers have compatible contracts.

## Fix first, establish the baseline, then refactor

**Reverting a refactor must leave the correctness fix and its regression test
intact.** Never make a known defect the expected result of a migration.

1. **Reproduce.** Name the violated contract and the independent oracle. Write
   a [failing regression test](../../TESTING.md#2-red--green) and verify that it
   fails for the intended reason on the affected route. If no contract is
   broken, it is not a `fix:`. Bring the behavior to the lead as a product
   decision, as with the shared JSON instruction that lengthened Qwen4's output.
2. **Fix the cause.** Make the smallest coherent correction, including any
   structural change needed to fix it properly. In 1A, pass the actual outcome
   from dispatch rather than copying the sampler's JSON exception into the
   formatter. Leave the wider consolidation for the refactor.
3. **Validate and commit `fix:`.** Run the regression and affected suites.
   Exercise the production path through `hipengine serve` or
   `hipengine.LLM.generate()` and confirm which route ran. If the fix slows
   production beyond repeat-run variation, look for a cheaper one, then bring
   the measured tradeoff to the lead before it becomes the default. Commit the
   fix, regression test and any required contract updates together.
4. **Establish the corrected baseline.** Pin the fix revision. Record the
   intended behavior change, the checks that now pass and the production cost
   under the same workload. Use that revision for the readiness review and
   before/after comparison, not the faster or slower defective run.
5. **Refactor against that baseline.** After the step's readiness decision,
   keep each `refactor:` commit behavior-preserving and independently
   reversible. Keep deliberate execution optimizations in separate `perf:`
   commits with their own speed and quality evidence.

If the existing structure prevents isolation, first characterize the unaffected
behavior and extract only what makes the defect testable. A pure move is its own
commit with the [lighter check](#regression-readiness-before-migration). Any
other change the test needs belongs in the fix. Neither needs the step's
go/no-go. Do not use this exception to start the wider migration.

**If a defect cannot be fixed yet,** the lead may approve continuing. Isolate
that failure in a focused test or a single parameter case. Mark only that case
`xfail(strict=True)` with the reason and fix owner. Keep setup, route checks
and unrelated assertions outside the expected failure so other regressions
still fail. Exclude only the known defect from the comparison. An unexpected
pass fails the suite: verify the fix, remove the marker and refresh the baseline.

| Discovery during migration | Action |
| --- | --- |
| The same failure reproduces on the pre-migration revision | Pause the affected work. Fix it independently against that revision, refresh the baseline and rerun the affected checks before resuming. If it cannot be fixed yet, use the exception above. |
| The migration introduced the failure | Repair or revert the responsible move. Keep the approved baseline and expectations unchanged. |
| The defect is unrelated to the step | Record it in the step's worklog entry for separate triage. Continue only where it cannot invalidate the comparison. |

## Proposed campaign roles and review process

| Role | Proposed model | Responsibility |
| --- | --- | --- |
| Orchestrator | `gpt-6.3-astra` | Scope each change, pin the baseline, verify results and resolve review findings. |
| Coding subagent | `ds41f` | Write the regression test first, implement the scoped change and report the checks run. |
| Review subagent | `gpt-6.3-astra` | Start with fresh context. Trace decision ownership and find regressions the tests could miss. |
| Additional independent reviewer | Claude Opus 5.6 | Challenge fallback behavior and the evidence for preserved speed and output quality. |

At regression readiness and before accepting a migration, give both reviewers
the same revision, diff, requirements and test or benchmark evidence. Ask them
to answer the [review questions](#questions-for-reviewers) independently before
sharing findings. The orchestrator checks findings against the code or a
reproducer and records the outcome. Review does not grant migration approval.

For Opus, confirm the model ID and pipe the review brief and diff to Claude
Code directly with `claude -p --model "$OPUS_MODEL_ID" --tools "Read,Grep,Glob"`.
No ACP adapter is required.

## Regression readiness before migration

**One lead go/no-go per substantive migration:** one each for 1A, 1B, 2, 3
and 4, then one per subsystem or model family in step 5. Approval covers all
extractions within that step. Reopen it only if scope, behavior or routes
change. A migration split into small extractions is still a migration.

Inventory, reproduction, regression tests, confirmed fixes and pure moves do
not need migration sign-off. The lead still decides product behavior, whether
to proceed with an unresolved defect and whether to accept a measured slowdown.
These decisions govern the work, never runtime admission.

1. Pin the revision, callers, supported routes and invariants, including
   failure, cancellation, fallback and cleanup. Record exclusions and why.
2. Test the owner alone and the contract at its consumers. Map each risk to a
   test or replay, an independent oracle and the actual assertion. Identify
   mocks, GPU skips and paths exercised only by fallback.
3. Show the important tests fail for the right reason on a known-bad revision
   or a reversible fault in an isolated checkout. Never commit the fault.
   Confirm green on the good baseline. Land missing tests separately first.
4. Record a live baseline via `hipengine serve` or `hipengine.LLM.generate()`
   for affected routes. Record commands, revision, host, model/quant, profile,
   schedule, actual route and relevant cost. Don't freeze a known bug as a golden.
5. Have an independent reviewer identify a regression that might still pass.
   Close critical gaps or narrow the scope. Record the review, evidence links,
   residual risks and lead decision in the step's worklog. Reopen affected
   checks if behavior, scope or routes change. A green test count is not proof.

**Pure moves get the lighter check.** Only location changes. Ownership, call
order, evaluation time, imports and registration effects, resource lifetimes,
errors, public compatibility and policy stay the same. Run targeted tests, the
[default unit tier](../../TESTING.md#6-validation-tiers) and one live route check.
Update patches at their use sites; leave no private forwarding alias. Compare
speed if the move touches per-token or launch code. If uncertain, use the full
review. Neither 1A nor 1B is a pure move.

## Acceptance and rollback

- **Substitute a legal input or implementation.** Vary page placement, stream
  chunking, provider acceptance or workspace alignment. Consumers must still
  meet the declared contract without edits. A controlled fixture is enough for
  this check; a second production implementation is unnecessary. It does not
  replace live validation.
- **Compare like with like.** Rerun the same detectors on both sides. Keep
  ownership exact and same-schedule determinism. Different valid schedules need
  not be bit-identical. Separate arithmetic and default-route changes and apply
  [execution profiles §4](../../EXECUTION-PROFILES.md#4-the-production-quality-gate).
- **Measure the affected phase and end to end.** For substantive moves alternate
  baseline and candidate on one host per [BENCHMARK.md](../../BENCHMARK.md).
  Compare equivalent verified outcomes. Predeclare acceptable variation from
  repeats; check latency, throughput, memory and cache reuse as applicable.
- **Stop on unexplained divergence or slowdown beyond that variation.** Revert
  the isolated move, keep useful tests. Remove superseded reads and branches
  when moving the owner, not legitimate fallbacks. Don't leave a second path.
- **Review locality.** Can another reader explain a normal run and an exception
  from the owner, contract and diagnostics? Name the distant assumption that
  disappeared and any remaining deliberate crossing. Decide whether to continue.

## Questions for reviewers

- Which assumption would still force someone to read a distant implementation?
  Cite the writer, consumer and a valid change that would surprise it.
- Which failure would pass today's tests, and which observation would expose it?
- Does the server pilot make the actual decision easier to find under concurrency?
  Are the crossing comments useful, or could the contract remove the exception?
- After the server, would a different boundary prevent more regressions than KV,
  session state and speculation in that order? Give an incident or consumer.
