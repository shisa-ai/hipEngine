---
status: current
owns: Execution-failure containment and per-request eligibility under group execution: the recovery and scheduling half of the exact-ownership contract.
---
# Execution ownership: failure containment and group eligibility

These two contracts extend the exact-ownership table in
[`../EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md) §3. They bind every
profile. Read this when you touch the runner, scheduler, recovery, or group
execution.

## Execution failure containment

Containment is a recovery contract, not an exception handler or a prerequisite
for running a previously untested workload. After an actual failure, a raised
`ValueError` does not prove that no device work or shared-state mutation preceded
it. A blanket catch-and-continue fails this contract.

A runner may retire the smallest affected ownership scope it can establish and
keep serving only when its containment claim establishes both:

- **Quiescence:** all outstanding work that can access the affected resources
  has completed, including prior queued work and cross-stream dependencies.
  Reporting a device error alone does not establish safe resource reuse.
- **Reclaimability:** the named requests can be retired without invalidating
  survivors. Account for device buffers and host-side leases, reference counts,
  scheduler records, provider claims and graph references. Cleanup must finish
  before affected resources are reused.

The affected scope may be one request or a packed/shared ownership group. A
single triggering request does not imply that all preceding mutations were
request-local. Naming fewer requests than the failed work item asserts that all
unnamed rows still hold valid canonical state. The current claim API refuses
IDs outside the failed work item; if the affected scope cannot be contained
within it, the service must stop rather than omit affected owners.

The claim records affected IDs, phase, work kind, cause and mutation status.
Mutation status describes what happened; recovery outcome is a separate
assertion, not part of the definition of `committed`:

| Mutation | Meaning | Claimable |
| --- | --- | --- |
| `none` | The step raised before its first device call; host bookkeeping may still need cleanup. | Yes, once quiescence and reclaimability are established. |
| `partial` | Device work started; no canonical commit was claimed. | With runner-specific evidence of safe rollback, rebuild or retirement. |
| `committed` | A canonical commit happened before the failure. | With runner-specific evidence that committed state and emitted output remain consistent, or that safe restoration/retirement is complete. |
| `unknown` | The runner cannot establish the mutation window. | No. Recovery evidence must first resolve the status; otherwise the failure stays fatal. |

The recovery path must distinguish a recoverable refusal from an unhealthy
runtime. A classified resource refusal before device mutation can be local;
an illegal device access, uncertain shared-state mutation, unavailable runtime
needed for recovery, failed quiescence check, or unprovable cleanup requires a
controlled stop. Exception type alone is neither a recovery proof nor a
universal fatal classification. Unimplemented recovery is a concrete limitation
after a failure, not a reason to reject ordinary execution in advance.

An unsupported-shape refusal from an optional packed route (`NotImplementedError`
from a packed prefill or verifier layout check) is a route decision, not a
runtime fault, and it must never become the terminal outcome of a request that
already published output. A recovery path that runs after a canonical commit
re-routes the affected rows through the registered strict per-session route with
the same tokens and cursors, and records the route change as a fallback reason.
Only rows whose KV layout the strict route cannot represent (a shared or shifted
allocation that requires the block-table-aware entry) may fail closed, and the
failure then follows the containment rules below rather than surfacing as a
request-parameter error.

Fatal is a controlled stop, not a silent one. The service reports `ok`,
`unhealthy`, or `closed`; an unhealthy report names the failing phase, the
deepest frame, and affected IDs when known. Readiness reports the same state
with `ready: false`. Active requests receive a terminal error naming the fatal
cause, and queued or later submissions explain the refusal instead of returning
generic memory advice. Restoring a healthy runtime is required before serving
resumes.

Containment preserves survivors' committed output and authoritative ownership,
positions, KV and recurrent state. At the recovery boundary, compare state
against a control with the same committed history and schedule. If subsequent
group width or scheduling changes, future arithmetic follows the declared
profile: production uses its numerical/task and same-schedule determinism
gates, not unconditional ID equality to a differently scheduled run.
`batch_invariant` retains its stronger composition guarantee.

Validate the recovery mechanism with:

- local prefill and decode failures, including failures before device launch;
- a failure inside a packed group and both narrow and group-scoped retirement;
- cleanup failure, a simulated fatal device state and refused containment;
- survivors' state/ownership checks and profile-appropriate output controls;
- a successful subsequent request after recoverable failure;
- terminal errors carrying phase, affected IDs, work kind, mutation class and
  cause, with no lost or duplicated committed output.

The unit coverage for these items is
[`tests/test_unit_generation_execution_failure_containment.py`](../../tests/test_unit_generation_execution_failure_containment.py)
(contained and refused prefill, grouped-prefill, decode and speculative
failures, a committed cycle, cleanup failure, a simulated fatal device error and
the service-level unhealthy report) plus the adapter verdicts in
[`tests/test_unit_qwen35_gguf_mtp2_seam.py`](../../tests/test_unit_qwen35_gguf_mtp2_seam.py)
and the shared decision table in
[`tests/test_unit_speculative_failure.py`](../../tests/test_unit_speculative_failure.py).
[`tests/test_unit_cycle_failure_engine.py`](../../tests/test_unit_cycle_failure_engine.py)
fails a cycle at ten points through the engine loop, checks the tokens the client
gets, and checks that later requests still draft.

This is fault-class and ownership coverage, not an allowlist of every exception
message or workload permitted to run. Add a reproducer when a new failure is
observed and repair or scope that failure.

**Implemented scope:** the resident GGUF runner's `contain_execution_failure`
claims `none` and `partial` for prefill and decode, and `none`, `partial` or
`committed` for a failed speculative cycle, always after synchronizing the
affected runtimes. The resident PARO runner claims failed speculative cycles
only; its other failures stop the service.

- `none` covers a step that never advanced a row's device state: it raised
  before any device call, or its decode phase completed with no packed work
  (every row's first token came from prefill). The claim names the row whose
  failure the runner attributed, and the work item's rows when it could not.
- `partial` covers a prefill or decode step that entered its device phase
  without claiming a canonical commit. The runner marks every row immediately
  before its first device call and every row of a grouped prefill call, so the
  claim names exactly the rows whose device state may have advanced, plus the
  row whose step raised so its failure is reported; rows the step never reached
  stay canonical and are left unnamed. The loop retires the named rows through
  the same request-owned release path a single-row claim uses. For prefill,
  canonical device state does not imply that a planned prompt chunk ran:
  `unexecuted_prefill_request_ids` names surviving rows whose selected chunks
  never executed. The loop rewinds only those scheduler cursors before retry,
  validates that they are distinct in-scope survivors, and does not rewind them
  twice when resumable prefill already deferred the work. Completed buffered
  chunks are not replayed, even when they made no device call.
- A speculative cycle asks its resolved adapter for the mutation class and the
  rows it cannot prove canonical. A cycle whose adapter recorded a canonical
  commit before the failure (the eager commit path publishes the row's visible
  tokens and cursor, leaving the outer scheduler behind it) is `committed` and
  cannot fall back to autoregressive decoding; a cycle whose device cursors
  moved without a recorded commit is `partial`. Rows the cycle left canonical
  are unnamed and continue.

It conservatively refuses every `HipError` (the device itself reported a fault,
so shared device state is unproven), a missing or failing runtime, a device
phase that raised before it could establish that no row reached device work, an
adapter that cannot narrow the mutation window (including a physical target
commit that may or may not have landed), and every phase that does not mark its
device window. That is the current implementation, not a permanent rule that
every HIP error is unrecoverable. `unknown` is never a successful containment
claim: a refused failure is reported as a fatal `GenerationExecutionFailed`
whose `state_mutation` is `unknown`, so `health()` and a later refused
submission name the phase, the affected rows and the deepest cause.

`CycleRecovery` in `hipengine/generation/speculative_failure.py` decides what each
request does after a failed cycle, for every MTP adapter and for both resident
runners:

| Next step | When |
| --- | --- |
| One plain step, reported as `cycle_failed`, then drafts again | The state is proven and this is the request's first recovered failure |
| Plain decoding from here on | The state is proven, but this is the second recovered failure, the target was rebuilt, or the adapter's drafts cannot follow a plain step (PARO) |
| The request ends | It has committed tokens the scheduler does not have, its target may have advanced, its undo did not complete, or the adapter refused the request before touching the device |
| The service stops | A device fault, a broken page lease, a reservation that cannot be freed, a group commit that nobody can scope, or a recovery that itself fails |

- Each request gets its own answer. A lost request does not end its peers, and a
  request that ran out of retries does not end theirs either.
- An adapter supplies facts and mechanics: which undo is outstanding, which target
  may have advanced, how to undo the cycle, rebuild the target and release drafts.
  It holds no policy. Its `rollback_cycle` only undoes.
- The engine asks after every failure, also one raised before there is anything to
  undo. A limit that must hold for every failure therefore belongs in
  `CycleRecovery`, not in `rollback_cycle`.
- The runner records which requests the current cycle committed, and the next cycle
  clears that record. It must outlive the adapter's call: until the engine has
  accepted the result and released the claims, those tokens exist only in the runner.
- The engine announces a cycle to the runner (`begin_speculative_cycle`) before
  anything else in it. A failure at any later point must not be judged by the record
  of the cycle before.
- One cycle at a time holds the adapter's reservation, and the planner drafts for
  nobody while it is held. If its release fails, the recovery frees it, but only if
  the failed cycle owns it and the device is quiet. Otherwise the service stops:
  serving on would end drafting for every later request without reporting a failure.

## Per-request eligibility under group execution

Request identity, authoritative state and implementation capabilities belong to
the request. Physical width and the selected execution route are scheduling
choices subject to those capabilities. A group may legitimately own shared
workspaces, graphs and transactions; it must not erase per-request eligibility
or transfer state between requests.

Resolve each request's supported semantics, provider readiness, storage and
bounds before combining compatible work. Missing benchmark coverage alone is
not ineligibility (section 1.1). Then select a valid schedule under declared
compatibility, resource, fairness and cost policy:

- a neighbor's context miss, provider refusal or verifier mode must not be
  copied into another request's eligibility;
- consider supported partitioning rather than blindly downgrading the group;
  partitioning preserves stable slots and executes each selected row once,
  without duplicated work or starvation through the existing scheduler;
- a scheduler may choose another valid route, including packed AR instead of
  costly serial MTP groups, for a concrete compatibility, resource or economic
  reason. Report that scheduling reason separately from per-request refusal;
- preserve the original request-local reason when it falls back. A generic
  group resource miss must not conceal a different cause;
- a local graph/schedule transition must not permanently revoke eligibility.
  Re-evaluate subsequent work and use an appropriate fast path when available;
- survivors retain canonical state and profile-correct execution when a peer
  falls back or fails.

This is not a guarantee of every request's fastest standalone route, identical
latency regardless of neighbors, or MTP at any cost. It forbids accidental
ineligibility propagation and requires accountable scheduling. Validate it with
mixed contexts, ready/refused providers, cache hits/misses, modes and live
membership, measuring both correctness and actual route/latency behavior.

**Implementation gap:** a group-level resource-claim miss can still downgrade
every row and replace its reason with the group's. Per-request eligibility and
compatible grouping before those checks remain implementation work; this
contract does not claim they are already fixed.

