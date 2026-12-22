---
status: current
owns: Direction, work order and proof for making hipEngine changes local to one subsystem without losing production speed.
---
# Refactor campaign: keep changes local, keep the speed

**2026-12-22.** The lead agreed the priorities, the server-first order and the
lighter check for pure moves. No production code has moved yet. Counts below
are from `5275361a1` and will age; re-measure before relying on one.

## Priorities, in order

1. **Production speed and output quality.** Nothing here justifies a slower or
   worse default route.
2. **Locality.** Among options that perform the same, prefer the one where a
   correct change inside a subsystem needs no edits or review outside it.
3. **Discoverability.** Keep related code together. When something has to cross
   subsystems, make the crossing easy to find.

Locality is a strong preference, not a gate. If a measured speed win needs a
boundary crossed, cross it and mark it as described below. Do not decline or
delay the win.

The test of success is practical. Someone replacing the prefix cache's eviction
order, a sampler or a kernel's scratch layout should be able to run that
subsystem's tests, make one speed check, and be done. They should not have to
read a 36,000-line runner to find out who depended on the old behavior.

## What local looks like

- **One owner decides, once.** It returns a small, immutable result. Consumers
  use the result and do not work the decision out again from raw state.
- **The contract says what consumers may rely on,** including facts that fast
  code needs, such as contiguous placement or alignment. Anything unlisted is
  free to change.
- **The owner is tested alone, and consumers are tested against any valid
  result,** including awkward ones such as fragmented pages.
- **Variants are chosen by the owner or the kernel registry,** not by `elif`
  branches in later code.
- **Boundaries sit at request, batch or chunk setup.** Add no work per token,
  per layer or per kernel launch.
- **A contract change breaks its consumers loudly,** through a type, a missing
  name or a failing test. Nobody should have to search for what it affected.

`KVLiveSpans` and the four-axis kernel registry already work this way. Copy
them before inventing a new pattern.

Contracts cost effort. Write one where code changes often or where a leak has
caused a bug. Leave stable code alone. A contract is usually a typed result, its
docstring and its tests. It needs a document only when several subsystems share
it, and then it belongs in the existing [reference docs](../reference/README.md).

### Code that crosses subsystems on purpose

Fused kernels, captured decode graphs and packed execution are fast because
they combine steps that would otherwise be separate. Keep them, and:

- Give the combined path one named owner.
- Keep the unfused path registered as its fallback and reference.
- Put one comment where the crossing happens, naming both sides and the fact it
  relies on. For example:
  `# Crosses: KV placement -> attention. Needs contiguous pages.`

`git grep "Crosses:"` then lists every deliberate crossing. The comments are the
only list, so there is no second copy to go stale. Step 1 adds this to
[Where to put a change](../ARCHITECTURE.md#where-to-put-a-change).

## Where changes leak today

These come from a one-off source scan that matched names, so treat them as
approximate. They show where to look. They are not targets: renaming a private
attribute to a public one would lower the count and fix nothing.

- Code in 56 files uses another module's private attributes about 724 times.
  `runtime/` and `generation/` account for 93% of those uses.
- About 132 of them go through `getattr` or `setattr` with a string, which a
  rename or type check will miss.
- 282 private names are imported across modules. The Qwen GGUF runner and its
  generation adapter are the most common sources.
- The Qwen session class has 211 instance attributes. Of the 50 written by
  verification and speculation methods, 36 are also written by other methods.
- In `server/api.py`, `stream_completion_one` shares 489 of its 535 non-blank
  lines with `stream_chat_completion`.

Two recent bugs show the cost. They are examples, not the scope:

- **Prefix-cache history changed the output.** Requests that missed the cache
  still produced different tokens once it held enough earlier prompts. Early
  evidence points to page placement selecting different arithmetic, which is not
  yet confirmed. Other agents own the cause and the fix.
- **A thinking budget also carried the answer boundary.** Relaxing the budget
  for speculative decoding removed the tracker that kept forced JSON out of the
  reasoning block. Nothing in the budget's interface said it did both jobs.

## Work order

The [subsystem map](../ARCHITECTURE.md#subsystem-map) names the owners. Every
subsystem is in scope, and the order follows cost and benefit. After each step,
decide whether the next one is still worth doing.

1. **Agree the boundaries.** For each subsystem in the map, record what it hands
   out, what consumers read behind its back, and which crossings are deliberate.
   Add the crossing convention to `ARCHITECTURE.md`.
2. **Server, as a cheap trial of the method.** Merge the two near-identical
   streaming handlers into one core, with each endpoint supplying its own event
   format. Resolve the speculative thinking policy once per request; 12 call
   sites resolve it now. The thinking-budget code is being edited by someone
   else, so coordinate first.
3. **KV and prefix reuse to model execution.** The KV owner returns an explicit
   placement result, and the runner stops inspecting page layout itself. Write
   the contract and its tests now. Change the code after the prefix-cache bug
   above is fixed.
4. **Qwen session state.** Give each group of attributes one writer, starting
   with verification.
5. **Speculation adapters.** `hipengine/generation/qwen35_gguf_mtp2.py` has the
   most private-attribute uses of any file, about 84.
6. **Remaining subsystems and model families,** worst leaks first.

Move code between files only when that gives it a clearer owner or puts related
things together. A smaller file is not a result by itself.

## Proof for each step

**Every step**

- **Swap test.** Put a different valid implementation behind the boundary, such
  as another eviction order or deliberately fragmented pages. Consumers must
  pass without edits.
- **Speed.** Compare before and after on a real model through `hipengine serve`,
  alternating runs on one host as in [BENCHMARK.md](../BENCHMARK.md). Measure the
  affected phase and end to end. Fix or revert a slowdown larger than the
  variation between repeat runs.
- **Clean finish.** The old branches and the reads behind the boundary are
  deleted in the same step. No second path or new flag stays behind.
- **Reversible.** Each step can be reverted by itself. Arithmetic changes go in
  separate commits, under the [quality gate](../EXECUTION-PROFILES.md#4-the-production-quality-gate).

**Pure moves** keep behavior, state ownership and call order unchanged. They need
the targeted tests, the default unit tier and one real request confirming the
intended route. Leave no private alias at the old location, so a test that
patches the old name fails instead of silently patching nothing. The speed
comparison is needed only when the move touches code that runs per token or per
launch.

**Everything else** also needs a readiness review before production code changes:

1. List the behavior that could regress, including failure, cancellation and
   fallback paths.
2. Name the test and independent oracle that would catch each one. A test that
   only checks metadata, or skips without a GPU, does not count for the real path.
3. Show that the important tests can fail. Use a known-bad revision or a small
   injected fault in a separate checkout. Never commit the fault.
4. Land missing tests first, in their own commits, and record a baseline from a
   real request.
5. Have someone other than the implementer look for a regression that would still
   pass. The lead then decides go or no-go, recorded in the step's worklog entry.

This review orders the work. It is never a runtime check, and it does not hold up
urgent fixes or performance work outside the step.

## Limits

- **A contract covers correctness, not speed.** A correct cache change can still
  alter batch shapes or memory use, so performance work still needs one
  end-to-end run.
- **Placement and output.** By default, where pages land should not change the
  output for the same request and schedule. Any exception is written into the KV
  contract. Until the prefix-cache bug is fixed, this is the goal, not the
  current behavior.

## Not in scope

A universal runner or planner, kernel or arithmetic changes, new flags, line-count
or leak-count targets, and automated gates on either.

## Open questions

- Which subsystems change often enough to deserve a contract first, beyond KV
  and speculation?
- Which existing crossings are deliberate and fast, and which are accidents?
- Is the `Crosses:` comment enough to find crossings in practice? Check after
  step 3.

The previous version, at `2d8866f6b`, has the detailed source trace for both
example bugs and candidate tests for them.
