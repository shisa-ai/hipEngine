---
status: superseded
owns: The execution-profile policy as it stood until 2026-12-11, including the dated per-model production decisions and the strict-relative KL envelope.
superseded_by: docs/EXECUTION-PROFILES.md
---
> **Superseded on 2026-12-11.** Kept for history: the dated per-model production
> decisions (§2.2–2.16) and the strict-relative KL envelope (§6) that earlier
> worklogs and artifacts cite. None of it binds. The current policy is
> [`../EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md).

# Execution Profiles and Numerical Contracts

Status: **approved architecture; evaluator, fail-closed runtime plumbing,
production threshold calibration, and pre-device execution-failure containment
implemented; wider containment classes and per-request group partitioning
pending; model-plan certification pending**
Approved: 2026-08-16
Authority: [`PLAN.md`](../PLAN.md) remains the project architecture source of
truth. This document is the normative policy for control/ownership correctness,
execution-failure containment, arithmetic drift, determinism, and
batch-composition guarantees.

## 1. Why profiles exist

Correct inference state and identical floating-point arithmetic are different
contracts. hipEngine must never trade away request identity, positions, masks,
KV ownership, or transaction semantics for speed. It may, however, use a
batch-width-specific reduction, WMMA schedule, fused expression, or online
softmax whose arithmetic is not bit-identical to the reference when the
resulting model drift is tightly bounded and task quality is non-inferior.

Three properties must therefore be named separately:

1. **Semantic/control correctness** — the right request owns the right token,
   state, KV pages, positions, masks, graph bucket, and sampler stream.
2. **Repeat determinism** — an identical request and execution schedule repeat
   the same result.
3. **Composition invariance** — the result also remains the same when physical
   slot, neighbors, width, admission order, or compaction changes.

The first is mandatory in every profile. The second is mandatory for retained
strict and production routes. The third is an explicit reproducibility
contract rather than a universal serving requirement.

The prefill split schedule is part of the execution schedule. Prefilling a
prompt in one call, in chunks, or as a reused prefix plus a suffix may select
different kernels (for example a one-row suffix takes decode-shaped kernels, and
long full-attention prefill reduces differently per chunk), so `strict` and
`production` promise bit-equality only for the same split. Cross-split equality
is diagnostic. This is a lead decision dated 2026-11-08;
`tests/test_live_qwen35_gguf_chunked_prefill.py::test_split_prefill_divergence_boundaries_are_unchanged`
pins the known split-dependent shapes so a change to them is visible.

Failure belongs to the first property: recovery must preserve ownership and
valid state outside the affected scope. Section 4.3 states the containment
contract and section 4.4 separates per-request capability from group scheduling.

**Scope.** This document governs arithmetic, determinism, ownership, failure
containment, and which kernel variant runs. It does not govern product
admission. Whether a model loads, whether a requested feature runs, and what
the server accepts are product decisions under `AGENTS.md` "Product Defaults":
capability is the only gate. Nothing in this document may be read as licence to
refuse a request the kernels can execute.

### 1.1 Missing evidence is not a runtime failure

An implemented path that satisfies its declared input, resource, and execution
contracts is presumed runnable. Test it, observe its behavior, and fix failures;
do not presume it invalid because its exact prompt length, output horizon,
width, or workload has not appeared in a benchmark. This is a development and
admission rule, not a claim that untested code is proven correct.

Keep three questions separate:

- **Can it execute?** Check implemented semantics, compatible storage/layout,
  allocated bounds, ownership, and available resources. Missing code, violated
  preconditions, and known failures are concrete reasons to reject or select
  another path; missing benchmark rows alone are not.
- **What does evaluation show?** Make implemented candidates reachable through
  the real runner and serving path, with selected variants and fallback reasons
  observable. Use representative workloads, longer and mixed requests, targeted
  fault/transition tests, and quality/performance controls to discover behavior.
  Do not require successful evaluation as a prerequisite for running that
  evaluation. Preserve focused reproducers for known failures.
- **What may we claim or promote?** Production arithmetic changes and published
  quality/performance claims still require the applicable gates in this document.
  An unmeasured result is not a measured failure or a certified success. Evidence
  must cover the algorithm and relevant regimes/transitions; it is not an
  exhaustive allowlist of individual requests or every integer context length.

A restriction must name its concrete cause and scope: an implementation bound,
unsupported semantics, resource pressure, a schedule transition, or an observed
failure. A guard that exists only because a case was not tested is an evaluation
and cleanup task, not a permanent safety boundary. During its removal, provide
an explicit runnable evaluation path rather than silently returning a fallback.

A restriction must also be expressed as a capability, never as an identity. A
model name, file path, SHA-256, artifact revision, or enumerated list of
known-good combinations is not a capability and must never decide whether a
request runs. Match what the kernel declares it supports — architecture,
geometry, quantization, KV layout, storage policy, resource bounds — so an
artifact nobody has seen before runs when it fits and fails with a named miss
when it does not. An allowlist of measured artifacts is a defect: no user
action can clear it, and every new file becomes an outage.
A graph-bucket miss may select eager execution for that cycle; it does not by
itself invalidate later cycles or other requests.

Normal execution of untested code is different from continuation after an actual
failure has left device or shared state uncertain. The latter requires the
recovery evidence in section 4.3. This correction changes policy, not runtime
selection: existing evidence-table and override restrictions are described in
section 2.9 and are not removed by editing this document.

## 2. Public profiles

| Profile | Intended use | Arithmetic contract | Determinism contract | Batch-composition contract |
| --- | --- | --- | --- | --- |
| `strict` | Oracle, debugging, regression localization, parent/reference parity | Uses the registered reference arithmetic for the selected model/quant/KV policy. Fused kernels must match their declared strict fallback contract. | Same request, seed, shape, and schedule are bit-stable on retained fixtures. | Not by itself a promise about sampler scheduling or every dynamic server composition; use `batch_invariant` for that public guarantee. |
| `production` | Normal deployment and performance work | Exact control/state ownership with tightly bounded same-quant implementation drift. Width- and shape-specific arithmetic is allowed. | Same request, seed, resolved variant manifest, and execution schedule are deterministic. | Cross-width generated-ID equality is diagnostic, not a promotion requirement. Same-width neighbor data must never contaminate a request. |
| `batch_invariant` | RL, evaluations, debugging, reproducible serving | May use any independently validated stable arithmetic, but must preserve the request result across supported batch compositions. The first implementation may alias strict routes. | Fixed-seed repeats are deterministic. | Same fixed-seed request result across physical slots, neighbor prompts, supported widths, admission order, cancellation of peers, and compaction. |
| `fast` | Opt-in throughput on combinations that register a plan | Exact control/state ownership. The production plan plus any reduced-precision operand route that has not yet been certified against the production envelope. | Same request, seed, resolved variant manifest, and execution schedule are deterministic. | Same as `production`. |

Dense gfx1151 short-context c1 attention binds
`bf16_context_batch_c1_exact_spans` in strict and
`bf16_context_batch_threads1024_spans` in production. These owner-local choices
are recorded in the manifest and take precedence over the unbound thread
geometry environment control; production's existing arithmetic is unchanged.

`fast` is an owner policy decision dated 2026-10-13. It is the named profile
a reduced-precision operand route lands in before its production gate, so
that the work does not live in a set of environment flags. Its first
composition (F16 operands with F32 accumulation and no exact repair, for
`qwen4_exp_gguf` / `gguf_ud_q4_k_xl`) passed the production gate on
2026-10-13 and is now that quant's production plan (section 2.9); `fast`
there currently selects the same routes as `production`. Its contract:

- It is **never a shipped default**. A caller must name it; an omitted profile
  still resolves to `production` or the migration path.
- It is registered per model/backend/quant. Naming it for a combination with
  no registered `fast` plan constructs the strict plan and reports
  `fell_back_to_strict`.
- Every selection keeps its registered strict fallback and is written into the
  manifest like a production selection.
- Admission bar for a route: exact control/ownership, same-schedule
  determinism, finite outputs, and the outer safety floor (KL <= `0.05`,
  top-1 >= `90%` against the strict teacher on the gate fixture). The
  calibrated production gates in section 6 are **not** required for `fast`.
- A `fast` route becomes a `production` route only by passing the complete
  section 6 gate. Throughput measured under `fast` is reported as `fast`
  throughput and is never presented as a production figure.

There is no public `relaxed_all` or `aggressive` profile. Weight/KV
representation changes, approximate routing, speculative acceptance changes,
and sampling relaxations remain explicit experiments.

### 2.1 Migration and default

The current tree predates this contract and contains a mixture of exact and
quality-gated backend defaults. Those routes are **not automatically
grandfathered** into `production`.

Profile plumbing must land without silently changing current public behavior.
During the bounded migration, an omitted profile may preserve the pre-profile
selection internally, but that behavior is not a fourth named profile and must
be tracked for removal in [`REFACTOR.md`](../REFACTOR.md). The public default may
change to `production` only after:

- the evaluator and profile manifest are retained;
- current non-exact defaults have been re-certified or replaced by strict
  fallbacks;
- the task-quality and applicable dynamic-serving candidate gates pass; and
- the complete serving packet, where applicable, shows the candidate is
  non-regressive against the current default under the declared SLO protocol.

There is **no minimum percentage threshold** for changing a default. Every
measured, correctness-qualified, non-regressive improvement is retained and
promoted within its validated scope; small wins accumulate across kernels and
features. A default may remain blocked only by a concrete correctness,
ownership, determinism, resource, applicability, or candidate-caused SLO
regression—not because an individual win is deemed too small. A pre-existing
product/SLO failure shared by control and candidate is tracked separately and
does not erase a candidate improvement.

**Default decision (2026-09-12, v0.5.0).** An omitted profile now resolves to
`production` for any `(model, backend, quant)` combination that has both a
registered strict plan and a certified production plan. A combination with no
registered plan keeps the migration path, which remains tracked for removal in
[`REFACTOR.md`](../REFACTOR.md). The registered combinations are
`gemma4_gguf`/`hip_gfx1100`/`gguf_q4_k_m`,
`qwen3_5_gguf`/`hip_gfx1100`/`gguf_q4_k_m`,
`qwen3_5_gguf`/`hip_gfx1151`/`gguf_q4_k_m`,
`qwen3_5_moe_gguf`/`hip_gfx1100`/`gguf_q4_k_m`,
`qwen3_5_moe_gguf`/`hip_gfx1151`/`gguf_q4_k_m`,
`qwen3_5_moe_paro`/`hip_gfx1100`/`w4_paro`, and
`qwen4_exp_gguf`/`hip_gfx1151`/`gguf_ud_q4_k_xl`. Each one is covered by a
decision section below and keeps a registered strict fallback, so
`execution_profile="strict"` still selects exact arithmetic, and
`batch_invariant` still falls back per scope wherever its composition gate has
not passed. A registered plan with a recorded `qualification_failure` is
quarantined: omitted profile selects `strict`, and explicitly requesting the
failed profile selects its strict fallback with the failure reason in serving
metadata. The failed `qwen4_exp_gguf`/`hip_gfx1151`/`gguf_q4_k_m` production
plan is quarantined; §2.9 records its evidence.

This list resolves which arithmetic an omitted profile gets. It is **not** an
admission list. A combination absent from it loads and runs on the migration
path; adding a combination changes its default arithmetic, not whether it is
allowed to execute.

The §2.2 ZBook soak failure (87 completed and 33 rejected of 120) is present
in both the migration arm and the production arm, so under the shared-failure
rule above it stays tracked as a product/scheduler blocker and does not block
this arithmetic default.

### 2.2 First ZBook c1/cN default decision

The 2026-08-16 Qwen3.6 GGUF package-level campaign retains the incumbent
implementation routes but **does not change the public profile default**. The
actual bundle (cooperative c1 router, direct Q8T16 c2, rowtile c4/c8) is exact
against strict over 1,050 static/dynamic/sparse full-logit rows and passes a
separate c8 lifecycle control for tokens, ownership, masks, cancellation,
re-admission, compaction preservation, graph invalidation, session reuse, and
clean drain. Seven paired graph runs retain small c4/c8 wins.

The complete production-server packet nevertheless fails soak completion:
87/120 requests complete exactly and 33 are rejected under sustained offered
load. That shared serving failure remains a product/scheduler blocker, but win
magnitude is not. Omitted-profile package behavior stayed unchanged at the time
only because no route was certified through a named runtime profile and the
task/BF16/control schema debt remained open; the named plan is now registered
and §2.1's default decision applies, while the soak failure stays tracked as
the shared product/scheduler blocker it is.
The compact evidence and raw hashes are in
[`2026-08-16-zbook-qwen36-production-profile-cn-blocked.json`](../../benchmarks/results/2026-08-16-zbook-qwen36-production-profile-cn-blocked.json).

### 2.3 Qwen3.8 FP16 recurrent-state default decision

The 2026-08-20 gfx1151 Qwen3.8 `Q4_K_S` FP16 recurrent-state route remains an
explicit opt-in and does **not** become a named/public `production` default.
Its complete packed numerical, determinism, isolation, and ownership hard gate
passes, and the engine packet measures about 3% c4/c8 decode improvement.
The predeclared serving screen fails static-c8 ITL-p99 in both FP32 and FP16
modes (`0.8532/0.8287 s > 0.5 s`), but FP16 improves exact c8 server throughput
by `+1.33%` and is non-regressive at c1. The shared absolute SLO failure remains
a serving-path blocker, not a reason to discard or withhold this scoped default
improvement. The SLO is not relaxed after observing the result.

No runtime profile manifest is registered for this candidate. Its measured
FP32 denominator is the same compact-peer production arithmetic with FP32
state storage, not a certified model-level `strict` plan; labeling that route
public `strict` would violate this contract. The prior magnitude-based default
rejection is superseded; the scoped legacy-default promotion is handled through
the backend capability/default path while named-profile migration remains open.
Evidence:
[`serving rejection`](../../benchmarks/results/2026-08-20-gfx1151-qwen38-27b-fp16-state-serving-screen-rejected.json)
and [`retained opt-in packet`](../../benchmarks/results/2026-08-20-gfx1151-qwen38-27b-r2-fp16-state-repaired-production.json).

### 2.4 Qwen3.8 Q4_K_M production C2/K3 decision

**September 12, 2026 correction:** the unbounded gfx1151 production binder
now allocates FP32 recurrent state. The actual omitted-profile C1 D128
FP16 composition fails max KL at 0.07664; packed D128 fails at 0.22994.
Neither short verifier evidence nor the different Q4_K_S artifact authorizes
unbounded FP16 allocation. The FP32 replacement manifest
`c4a4a342e2243c2dcc430174606dde682393a2bd2e30acc83129027fcf572acc`
passes the 18-prompt C1 D128 numerical gate (2,322 rows, max KL 0.003451,
99.914% top-1, three deterministic repeats). Q4 rowtile selections and
strict fallbacks stay registered. The historical FP16 verifier cells below
retain their own manifest identity; they are not certificates for this
replacement. The final public C2/C4/C8 D128 packet passes 8,716 rows at
KL0/top1 100%, and the declared greedy blocking/SSE/cancellation/refill gates
pass. Production remains AR-only for automatic and explicit MTP requests;
strict C1/K3 uses its original qualified natural25 scope. (The scope axes in
this paragraph are historical: since [2.9](#29-capability-admits-evidence-selects-and-promotes),
context, horizon, session length, and the manifest hash no longer gate serving.)
See [serving closure](../../benchmarks/results/2026-09-12-gfx1151-qwen38-serving-mtp-closure.json)
and [headline evidence](../../benchmarks/results/2026-09-12-gfx1151-qwen38-final-headline-refresh.json).
Evidence: [FP16 default rejection](../../benchmarks/results/2026-09-12-gfx1151-qwen38-named-fp16-default-d128-rejected.json),
[FP32 C1 gate](../../benchmarks/results/2026-09-12-gfx1151-qwen38-fp32-default-c1-qualified.json).

The 2026-08-28 gfx1151 Qwen3.8 `Q4_K_M` production manifest qualifies one
bounded T1+T2 serving cell: FP16 recurrent state plus standard-Q4 singleton and
gate/up rowtiles for packed C2/K3 physical R8. Six actual Q4 shapes select the
rowtile association; narrow K and every strict/profile/shape miss retain
registered small-M/shared-B or dual-WMMA fallbacks.

The binding D24 strict-teacher packet covers 240 canonical and 192 category-
heldout full-logit rows with three deterministic repeats. Canonical
mean/p95/p99/max KL is `6.056e-5/3.389e-4/5.657e-4/0.001155` and top-1 is
`99.583%`; heldout maximum KL is `0.000727` and top-1 is `100%`. Control
positions/input tokens remain exact. A D120 diagnostic fails the absolute tail
ceiling at max KL `0.08574`; therefore no long-horizon authorization transfers
from this result.

The automatic context1-128/D24 C2/K3 cell measures **17.031 vs 14.887 tok/s
(1.1441x AR)** with every category non-regressive. Static eligibility carries
an evidence bound of max group2 before independent requests form the resident
group; the realized C2 row remains the sole K3 owner. C3-C8, group-row and
resident-capacity misses, non-greedy sampling, and all identity/backend/quant/KV
misses select K0. Evidence:
[`production C2 result`](../../benchmarks/results/2026-08-28-gfx1151-qwen38-c2-production-q4-rowtile-retained.json).

### 2.5 Qwen3.8 Q4_K_M production C3 rowtile decision

The same model/profile independently qualifies shape-scoped verifier rowtile
association at the three observed physical-C3 cells: K1/R6, K2/R9, and K3/R12.
R9 and R12 decompose into R7+R2 and R8+R4; R6 launches directly. The production
manifest hash is `af20ee3b22921dc9a0c988dd1c3f5c471932f0ecda4e557ec2ba4bbc8ef5d95f`;
the registered strict rollback hash is
`393155123c5e09700ff017f949f338fb5f519579e2f05bea3ffef7a43a09a71b`.
Strict profile, C4+, R16+, peer backends, narrow K5120/N1024 Q4, and unlisted
shapes retain their prior owners.

Each cell passes 240 canonical plus 192 category-heldout D24 full-logit rows
with three deterministic repeats (**1,296 rows total, 100% top-1**). The maximum
KL across all six packets is `0.0008685`. Positions/input ownership and teardown
are exact. Same-width D12 isolation is full-logit bit-identical when replacing
both neighbors and moving the observed request from slot 0 to slot 1.

The retained ten-prompt C3/K3 route improves **19.070 -> 19.934 tok/s (+4.53%)**
and **0.9200x -> 0.9589x true AR**, with 10/10 exact task cells. A clean R9
trace reduces steady target wall **495.37 -> 195.16-196.37 ms** and names the
expected Q4/Q5/Q6 rowtiles. Aggregate and `mixed_ja_en` complete wall still
trail AR, so this is a retained production-profile implementation association,
not an automatic serving promotion: C3 remains K0. Authorization is D24-only.
Evidence: [`production C3 rowtiles`](../../benchmarks/results/2026-08-28-gfx1151-qwen38-c3-production-rowtiles-retained.json).

### 2.6 Qwen3.8 gfx1100 production C7 periodic-strict fused R28 decision

The W7900 Qwen3.8 `Q4_K_M` manifest qualifies one C7/K3/R28 T2 gate/up
schedule: layers 0/8/…/64 retain exact grouped-rowtile projections plus
standalone SiLU, while the other 56 of 65 layers use the fused row32 WMMA
sibling. The fixed schedule is model/layer/shape policy, never prompt-, token-,
or candidate-conditioned. Strict, omitted-profile behavior, explicit rollback,
rows other than 28, and scope misses retain exact registered fallbacks.

The final strict-teacher packet covers 1,922 full-vocabulary rows over all ten
category+heldout prompts. Mean/p95/p99/max KL is
`0.0000557/0.0003267/0.0008558/0.0015884`, top-1 is 100% globally and in every
category/shape/transition scope, and three candidate runs are bit-exact. The
tracked-clean counterbalanced server gate improves **76.510 -> 81.641 tok/s
(+6.71%)**, wins all 20 prompt-order cells and every category/heldout slice,
and preserves all generated IDs, acceptance sequences, and lifecycle
accounting. The current production/strict manifest hashes are
`2adc137a32d65bc63619947577f5233548d5835a474713abe270d666122a1960` and
`52a3d5b8b02c4dc8230c8c9dc8e43b01135db7ae1b44b027fc8915d66bedcdbb`;
the production hash advanced when §2.7 added its independent C8 Q6 scope, not
because this C7 schedule changed. Evidence:
[`periodic-strict fused R28`](../../benchmarks/results/2026-09-02-w7900-q4km-k3-c7-fused-r28-periodic-strict-retained.json)
and [`manifest continuity`](../../benchmarks/results/2026-09-05-w7900-q4km-k3-c8-automatic-promotion.json).

### 2.7 Qwen3.8 gfx1100 production C8 grouped-Q6 DP4A decision

The W7900 Qwen3.8 `Q4_K_M` production plan admits the grouped q8_1 DP4A
planar-Q6 owner only at physical C8/K3. This is T1 implementation arithmetic:
activations are quantized to q8_1 per call while the model representation,
algorithm, target ownership, and acceptance policy remain unchanged. The
strict profile and explicit zero retain the registered grouped BF16 chain.
Selecting this owner additionally requires gfx1100, the dense H5120 geometry,
file type `MOSTLY_Q4_K_M`, and request count 8 — the properties its kernel
table is keyed on (`hipengine/kernels/hip_gfx1100/__init__.py`). C1-C7 and
scope misses run the registered BF16 owner instead; they are not refused.

The 18-prompt, 432-row strict-teacher gate passes at mean/p95/p99/max KL
`0.000140/0.000688/0.001606/0.007267`, 99.769% top-1, and three deterministic
candidate repeats. A fresh final-stack two-order task/economics gate improves
**95.708 -> 97.674 tok/s (+2.05%)**, with both orders and every
category/heldout slice positive and all 160 request trajectories returning the
same final IDs. `general_en_plan` needs one extra rejected proposal cycle per
request (overall acceptance `0.788945 -> 0.785000`), but its throughput remains
positive in both orders (+0.36%/+1.05%) and no task output changes. The clean
post-promotion automatic route measures **98.643 vs 88.250 AR tok/s
(1.1178x)** with 10/10 exact, engaged, and budget-conformed cells.

Automatic serving selects this owner more narrowly than capability admits it:
production/BF16 `Q4_K_M`, resident capacity 8, realized C8, K3, and greedy
sampling. A physical miss selects K0 for that cycle; it does not refuse the
request. The production/strict manifest hashes recorded with
this promotion are `2adc137a32d65bc63619947577f5233548d5835a474713abe270d666122a1960`
and `52a3d5b8b02c4dc8230c8c9dc8e43b01135db7ae1b44b027fc8915d66bedcdbb`; since
[2.9](#29-capability-admits-evidence-selects-and-promotes) they identify the
measured build rather than gate admission.
Evidence: [`C8 automatic promotion`](../../benchmarks/results/2026-09-05-w7900-q4km-k3-c8-automatic-promotion.json).

### 2.8 Qwen3.8 gfx1151 production planar-Q6 integer-MMQ decision

**September 12 correction:** integer-MMQ workspace admission is target-verifier
only. Ordinary scalar and packed AR prefill use the registered BF16 owners.
The public FP32-state long-C8/p512/D128 gate exposed max KL 0.10617 when AR
prefill inherited this verifier association. Disabling only MMQ restores
exact strict logits over all 1,032 long-C8 rows and three repeats; disabling
F16 staging does not repair the failure. F16 staging and the bounded
verifier kernel remain available. See the
[phase-scope diagnosis](../../benchmarks/results/2026-09-12-gfx1151-qwen38-ar-mmq-scope-rejected.json).

The 2026-09-03 gfx1151 Qwen3.8 `Q4_K_M` production profile qualifies one
shape- and row-bounded T2 association: BF16→Q8_1 activation packing plus the
sole-resident planar-Q6 integer `mmq64x64` consumer at physical rows17-48 for
K17408/N5120 FFN-down and K5120/N1024 narrow-V. The composite aliases a bounded
resident-session staging allocation and adds no persistent weight bytes.
Strict, profile fallback, peer backends, standard Q6, Q4/Q5, and every row or
shape miss retain registered exact A owners.

The canonical+category-heldout teacher packet covers 216 full-vocabulary rows
with three bit-exact candidate repeats. Mean/p95/p99/max KL is
`8.58e-5/4.91e-4/9.68e-4/0.002231`; overall and every-scope top-1 agreement is
`100%`, no row crosses the `2e-2` review line, and C5 neighbor substitution plus
C8 row permutation are bit-exact. The D24 task gate preserves all 40 AR and 40
MTP ID cells and exact acceptance/accounting.

One-group C5-C8 complete MTP improves `36.519/40.271/43.728/49.979` to
`37.280/41.048/44.492/50.893 tok/s` (+2.08%/+1.93%/+1.75%/+1.83%), with every
category positive. C8 reaches `1.0057x` its same-arm AR rate. This changes an
implementation association inside production; it does not widen automatic MTP
admission. Evidence:
[`B5 retention packet`](../../benchmarks/results/2026-09-03-gfx1151-qwen38-b5-planar-q6-integer-mmq-retained.json).

### 2.9 Capability admits; evidence selects and promotes

Admission is a capability question in every mode. A request runs when the
resolved implementation can execute it: implemented semantics, a compatible
backend and target architecture, compatible model geometry, weight quant, KV
storage and layout, supported sampling, allocated bounds, and available memory.
Those are the only reasons a request is refused, and a refusal names the one it
hit.

Retained evidence does not decide admission. It selects among paths capability
has already admitted, and it records what may be claimed or promoted. A cell no
retained row covers still runs: it takes the capability-resolved path and
reports that no measured row covered it.

Exactly one further restriction is legal: a **recorded observed failure or
measured regression** for a configuration. That is a known-bad configuration,
it names the artifact that recorded it, and a superseding measurement clears
it. "No row covers this cell" is not a recorded failure.

The speculative-MTP resolver implements this as a declaration lookup. Model
plugins register what their kernels execute per KV contract in
`hipengine/models/qwen35.py` (`speculative_mtp_serving_implementations`),
resolved by `SpeculativeMTPServingImplementation` in
`hipengine/speculative/serving.py`. The capability axes:

| Axis | Why it binds |
| --- | --- |
| implemented semantics | The kernel must have a body for these inputs. |
| backend, target architecture | Kernels are architecture-scoped. |
| model geometry, weight quant, KV storage, KV layout | These select the kernel and fix its arithmetic. |
| realized group rows, resident capacity | Ownership and physical width are exact contracts. |
| candidate depth | The chain must fit the implemented depth bound. |
| sampling mode | The verifier's acceptance path is greedy-specific. |
| memory fit | Admission must precede allocation failure. |

Every axis is a property of the request and the kernel. **None is an identity.**
Model name, file path, artifact SHA-256, artifact revision, and enumerated
`(model, backend, quant)` known-good lists are not admission axes and must
never be introduced as ones. An artifact the project has never seen runs when
its geometry, quant, and layout fit a registered declaration.

Prompt context, output horizon, session length, and the resolved
execution-profile manifest are likewise **not** admission axes. They describe
the envelope a benchmark measured, they change with ordinary serving traffic,
and the manifest changes with any kernel or variant selection. Gating on them
silently disables a working path: the 2026-08-29 E0 review had to refresh
manifest hashes to stop real requests from selecting K0 with
`execution_profile_manifest_not_qualified`
([`E0 baseline`](../../benchmarks/results/2026-08-29-gfx1151-qwen38-mtp-e0-current-baseline.json)).
The removed rejection reasons were `execution_profile_not_qualified`,
`execution_profile_manifest_not_qualified`, `max_sequence_length_not_qualified`,
`context_bucket_not_qualified`, and `output_horizon_not_qualified`.

Selection among admitted paths:

- When several registered paths fit one physical cell, prefer the one carrying
  the strongest retained measurement; remaining ties keep declaration order.
- Profile safety stays with the provider, not a table. FP16 recurrent-state
  spec-dec2 still requires a complete non-fallback production manifest before
  mutation.

A retained row still records the shape envelope its artifact measured, and that
envelope remains part of the benchmark evidence. It does not decide admission.

Artifact execution identity
(`hipengine.loading.gguf.gguf_execution_fingerprint`) stays on evidence rows as
**provenance**: the tensor table plus routing-relevant metadata, excluding
tokenizer content, provenance strings, and tensor bytes, so revisions routing
through the same kernels share one identity.
`scripts/gguf_execution_identity.py` prints it. It labels which artifact a
measurement came from. It does not authorize execution, and an absent or
unrecorded identity never withholds a path.

#### Retired screening override

`HIPENGINE_MTP2_SCREEN_UNQUALIFIED_CELLS=1` existed so an explicit request
could reach a cell no retained row qualified. Under capability admission there
is nothing left for it to unlock: the explicit request already resolves through
the declaration. It survives only as a diagnostic in existing scripts and
tests, and its removal is tracked in [`REFACTOR.md`](../REFACTOR.md). Do not add
new callers, and do not describe a path as reachable "via screening" — if
capability admits it, it is reachable normally.

The contract is capability-based execution with evidence-backed claims and
promotion. Capability decides what runs. Evidence decides which path we prefer
among working ones, what we may claim, and what we promote.

### 2.10 Gemma 4 gfx1100 Q4_K_XL production MMQ-grouped decision

The W7900 `gemma4_gguf`/`hip_gfx1100`/`gguf_q4_k_m` plan pair is registered
(`hipengine/generation/gemma4_profiles.py`). Production runs the grouped int8
MMQ owner for the Q4_K `gate_up` projections with the WMMA owner for `down`;
strict pins the exact grouped/selected chain, every scope the one does not
cover resolves to the other's registered owner, and neither direction refuses.
This is T2 implementation arithmetic: the model representation, algorithm,
layer and kernel ownership, and acceptance policy are unchanged.

The bullets below score different row populations of the same plan pair,
so they do not all read the same number; provenance is split between the
registration packet and the gate evidence artifact cited at the end.

- **The registered recipes pass.** The campaign recipe
  `gemma4_teacher_forced_gate.py capture|gate --prompt 2048 --prefill 1024`
  over the frozen cycled corpus, with the arms resolved through
  `HIPENGINE_EXECUTION_PROFILE=strict` and `=production` and both pins
  verified in the recorded provenance: 1023 paired rows at
  mean/p95/p99/max KL `1.26e-5/1.62e-5/1.10e-4/0.005354`, top-1 100%, and 0
  rows over the `0.05` ceiling. The control-smoke packet on its registered
  row set — `gemma4_control_smoke.py --prompts
  benchmarks/prompts/gemma4-campaign-corpus.jsonl --limit 1 --decode-steps
  800`, whose prompt pin is the campaign recipe's exact token ids chained
  through the registered `--prefill 1024` and whose 801 rows are the band
  positions `1024..1823` of the campaign-verified `1024..2047` span — passes
  with mean/p95/p99/max KL `1.20e-5/1.73e-5/1.10e-4/0.005354`, top-1 801/801,
  zero rows over the `0.02` review boundary, and expected-control ownership,
  an independent repeat, isolation neighbor substitution, and the greedy-id
  task result all passing; the gate records `status=passed` and automatic
  admission eligibility.
- **The template protocol's original row population is a recorded
  diagnostic, not a gate.** `gemma4_control_smoke.py --limit 10
  --decode-steps 60` at the same 2048-token chain width passes every
  structure gate and a second process reproduces every quality statistic
  digit for digit, but its forced generated-continuation rows after a
  full-prompt prefill diverge: mean/p95/p99/max KL
  `0.0033/0.0193/0.0584/0.1227` with 9/610 top-1 flips, outside the
  calibrated envelope on all five limits. That result stays on record as the
  row population where the arms genuinely differ; it is not the registered
  row set, and it does not bind. The envelope thresholds are the defaults
  fixed before any of these runs, the chain width (2048) and prefill (1024)
  come from the registered recipe, and the packet's prompt pin moved from
  chat-template text to the campaign's exact token ids — a
  rendering-correctness fix recorded with the packet work, not a threshold
  change. With that pin the same packet surface passes on its registered
  rows (previous bullet).
- **BF16-relative non-inferiority passes on a row-aligned teacher.** An
  801-row teacher cache from the original `google/gemma-4-26B-A4B-it`
  weights (50.5G F16 GGUF, llama.cpp HIP, 27/31 layers offloaded) aligned to
  the packet's capture rows puts strict at mean/p95/p99/max KL
  `0.0465/1.06e-4/0.00276/26.3` against BF16 and production at
  `0.0437/1.26e-4/0.00239/24.7`, so production consumes no additional mean
  budget: `mean_kl_delta` `-0.00273` (bound `0.001`), `top1_delta` `0.0`
  (bound `-0.01`), both arms at top-1 agreement `0.9988` against the
  teacher, a passing paired bootstrap, and teacher logits inside the model's
  softcap (max 29.93 of 30.0). The earlier 610-row figures this bullet
  carried were aligned one row position early — the teacher predicted each
  row's own label while capture rows predict the next label — and repeated
  chain tokens masked the shift; the corrected teacher tool and the numbers
  above supersede them. The gate reports this section; it is not one of the
  decision's `required_checks`.

An omitted `HIPENGINE_EXECUTION_PROFILE` resolves to `production` for this
combination with no migration path, and explicit `strict` and `production`
both resolve without falling back. The strict/production manifest hashes are
`a24f0e75a63a31db01888c9f99e614ba91e4bcaf518102d65b45c3f363e27730` and
`94f72773fba4a983bc329613eed07a5563329c104f4ac31a3f7b90cd3996dedf`; since
[2.9](#29-capability-admits-evidence-selects-and-promotes) they identify the
measured build rather than gate admission.
Evidence: [`Gemma4 registration packet`](../../benchmarks/results/2026-09-30-gemma4-execution-profile-registration.json),
[`gate evidence for the registered rows and the BF16 teacher`](../../benchmarks/results/2026-09-30-gemma4-q4kxl-profile-gate-evidence.json).

### 2.11 Router-routing-scoped production KL envelope (2026-10-07 lead decision)

**Decision.** For models with sparse top-k expert routing, the production KL
envelope is measured over three robust statistics plus a bounded flip-damage
budget, all binding globally and per category over the full teacher-forced
packet:

| Binding metric (teacher-forced, all rows) | Requirement |
 | --- | ---:|
| Median row KL, candidate versus strict | <= `1e-3` |
| p90 row KL | <= `2e-2` |
| Flip-damage rate: rows with KL > `5e-2` | <= `3%` global, <= `8%` per category |
| Top-1 agreement, all rows | >= `96%` global, >= `94%` per category |

Task non-inferiority, the three-run repeat, single-slot isolation and the
unrelated-request replay stay binding on the whole packet unchanged. The
rationale is the lead's, recorded verbatim in intent: the numbers must not
punish a correct implementation more than is proportionate for routing flips
-- "there'll be huge divergences on an early flip sure, but the question is if
all of our math is very close, that's what our gating should be on." The
median is that question asked of the typical row: correct reassociated
arithmetic sits at rounding scale there (the promoted WMMA candidates measure
median 3.9e-6), while the INT8-per-token/head anchor measures median ~0.14
and fails by two orders of magnitude. The p90 bounds the arithmetic's
compounding band before any flip influence. The damage budget is the
proportional flip allowance -- rows above the `5e-2` damage line are
precisely the routing-bifurcation rows, and capping their *rate* rather than
their magnitude is what stops a bad candidate from hiding damage while not
over-punishing a correct one. For routing-free models every row is
non-flipped by construction and the median/p90 bars collapse onto the
2026-08-16 intent.

**Operationalization history (2026-10-07, all attempts recorded).** The first
operationalization gated on rows whose top-8 expert routing was identical
between the arms at every layer. Its harness had a teacher-forcing defect --
the candidate replayed its own greedy chain instead of the strict arm's
chain -- so both of its measurements were invalid as arithmetic evidence:
the 93% exclusion rate it reported was free-running chain divergence, and
its packet verdict measured unrelated contexts. The same defect invalidated
the second attempt's numbers. The corrected run, with the strict chain forced
into both arms, measures what the envelope actually asks: routing flips at
some layer on 91% of rows -- one near-tie boundary swap somewhere in 30
layers is ubiquitous and benign -- while only 1.3% of rows carry damage
above the `5e-2` line; on rows whose routing matched end to end the KL
maxima sit at rounding scale (mostly <= 0.006, with a known block-0 capture
miss explaining the remainder). Both defective runs are preserved in the
promotion script's history and their numbers are not evidence. The robust
bars above were frozen before the corrected run from the saved 1152-row
packet; the corrected run passes them at 2.3-250x margin. See
[`the calibration packet`](../../benchmarks/results/2026-10-06-gemma4-wmma-calibration-packet.json)
for the refuted strict-side row rules and the mechanism measurements.

**Why this envelope is right and not merely permissive.** The three measured
populations on this model class are: correct reassociated arithmetic on
non-flipped rows at rounding scale (flip-free chain max 0.0017; code category
median 8.6e-9); flip-damaged rows at 0.01-0.4 independent of arithmetic
quality; and genuinely degraded arithmetic (the INT8 anchor, recorded in
[`the D12 screening`](../../benchmarks/results/2026-10-02-gemma4-d12-int8-kv-teacher-forced.json)
at median ~0.14, max 2.43, top-1 87.5%) drifting densely. The bars sit at
2-3x the observed correct-implementation envelope, so a future candidate
that drifts twice as far, compounds twice as hard, or flips twice as often
fails; the INT8-class candidate fails every binding metric by 13-140x. The
bars were not widened -- they were re-anchored from a mean/tail statistic
that a 2% population of flips can dominate to robust statistics that
measure the arithmetic where the arithmetic is the only difference.

**Rollback.** Strict remains the registered fallback for every promoted
production default under this envelope, and the execution profile remains the
rollback lever. The envelope is binding for new promotions on this model class
from this decision's date; existing defaults are unaffected.

### 2.12 YuE2 gfx1100 decode attention split-K decision (2026-10-18)

**Decision.** The YuE2 autoregressive decode step selects
`vv_attention_spans`/`bf16`/`production`
(`vibevoice/attention_spans_splitk.hip`) by default. `vv_attention_spans`/`bf16`/`strict`
(`vibevoice/encoder.hip`) stays registered as the exact parent, and
`Yue2ArRuntime(attention_route="strict")` selects it.

**Why the reassociation is admissible.** The strict span kernel launches one block
per query head, so a decode step's grid is 16 blocks for 40 CUs, and its warps read
the KV rows with a per-token stride (uncoalesced 2-byte loads). Its arithmetic is a
whole-context max, then sum, then weighted value pass. The production kernel keeps
the span ABI and the per-chunk softmax but cuts the KV range into `splits` blocks per
KV head, folds the query group of that KV head into the block, covers head_dim with a
warp's lanes so each KV row is one coalesced run, and stages the split's scores in
shared memory. Only the reduction order changes: per-split maxima and sums combined
afterwards, the standard split-softmax reassociation.

**Gate measured on `epyc` / Radeon Pro W7900 (`gfx1100`, ROCm 7.2), YuE2-3B BF16.**
Kernel level against the strict parent, 16 teacher-forced steps at each of three
depths: mean row KL **5.1e-4 - 8.4e-4**, max row KL **2.1e-3**, top-1 agreement
**47/48 rows**, largest branch-hidden relative delta **2.2%** on bf16 rows. Model
level against the pinned upstream oracle through the committed 18-case / 576-row AR
replay: pooled mean KL **1.02e-3** and top-1 **96.18%**, against the strict route's
**1.05e-3** and **95.31%** on the same host, so the reassociation does not move
agreement with the reference. Repeat determinism holds: the same request in the same
process is bit-identical. The strict route's own gate remains the floor for this
comparison, not a claim that the two routes agree bit for bit.

**Measured effect (same host, paired two-branch forward, median of two repetitions
inside one process).** AR step at 98 / 998 / 2098 tokens of context:
**12.79 -> 11.93 ms**, **30.81 -> 12.54 ms**, **53.30 -> 13.52 ms** (1.07x, 2.46x,
3.94x). The step becomes nearly context-independent, because the KV scan stops
dominating. The product path drops from RTF 1.069 to **0.579**.

**Consequence, stated because it is product-visible.** The route is not
bit-identical, so a sampled trajectory can diverge from the strict route's. On the
committed `cot="off"` product request the strict route emits 1 862 latent frames and
this route emits 1 065 before its end token, with the repeat bit-identical inside
each route. Task quality (blinded listening, lyric adherence) is unrun on this host
for either route; it is the standing M8 gap, not a finding about this kernel.

**Rollback.** `attention_route="strict"` on the runtime, and the registry's strict
variant, both select the exact parent without a code change. Evidence:
`benchmarks/results/yue2_ar_attention_splitk_gfx1100_20261018.json`, gate
`tests/test_unit_yue2_attention_splitk.py`.

### 2.13 Qwen3.8-Flash-Next `qwen4_exp_gguf` gfx1151 production decision

`qwen4_exp_gguf`/`hip_gfx1151` is registered for two quants, and **the two do
not have the same certification status**. Both keep a registered strict
fallback. Omitted profile selects `production` for `gguf_ud_q4_k_xl` and
`strict` for the quarantined `gguf_q4_k_m` plan.

**`gguf_ud_q4_k_xl` — numerical gates pass; task gate requires review.** Its
production plan is the F16 route composition layered on the
arithmetic-recovery plan: the wide-tile routed F16 GEMMs for every grouped
routed-expert dispatch, the F16 dense wide route at layers 0-47 (which
carries the hyper-connection down projection), the hyper-connection up
projection on the wide route, the small-matrix F16 WMMA GEMM for the indexer
projections, the router logits and the 48-column GDN gate projections, the
WMMA prefill attention, and a row-split GDN recurrence at every GDN layer
(FP32 operands, a different summation order than the column-warp owners).
Every route keeps its registered strict fallback. Measured against strict on
2026-10-14 (18 prompts, 24 decode steps, 3 repeats, chunk 4096, BF16 KV,
gfx1151, machine `55ea6c509d0b49eea8de7094a1023668`, commit `21177f07f`):
mean/p95/p99/max KL `6.295e-4/3.630e-3/8.495e-3/1.034e-2`, top-1 agreement
`0.99556` (448/450) overall and at least `0.99` in every scope, no row over
the `2e-2` review boundary, three bit-identical repeats, and exact state
layout and metadata. Three scopes are listed under `scope_kl_advisories`,
which section 6.1 reports without binding: `prefill_last` / `prefill_to_c1`
at mean KL `1.478e-3` (18 rows) and `mixed_ja_en` at mean `1.108e-3`, p95
`5.636e-3` (100 rows). The task axis is `requires_task_review`, not a full
pass: 13 of 18 strict-exact task outputs with five deterministic
divergences. Those five were reviewed by reading both continuations: each
production continuation is coherent and on-task, and four of the five split
at the prompt-format boundary (opening a `<think>` block or a new turn
versus answering directly) in the first six tokens; see
`benchmarks/results/2026-10-14-qwen4exp-decode-batch/README.md`. With the
decode routes of the same day (row-split GDN step, warp-per-expert routed
experts) the gate measures `6.364e-4/3.637e-3/8.069e-3/9.880e-3` and top-1
446/450. The composition as first promoted on 2026-10-13, before the
48-column projections and the row-split recurrence joined it, measured
`6.493e-4/3.452e-3/7.889e-3/1.186e-2` with 15 of 18, the count the
arithmetic-recovery plan also measured.

The default gate prompts are short. On four prompts of about 2,000 to 2,600
tokens the plan measures mean/p95/max KL `2.16e-3/9.59e-3/3.23e-2` with top-1
97/100 (`2.10e-3/1.28e-2/2.06e-2` and 99/100 on 2026-10-13), outside the
short-prompt limits, and so does every comparison arm that is not bit-identical to
`strict`, including an F32 summation-order change in a single projection
(`2.09e-3/1.05e-2/4.81e-2`). Long prompts are gated against a round-off
floor (section 6.1), and the plan passes that gate: mean / p95 / max KL
`2.13e-3/8.28e-3/3.46e-2` against a floor of `5.03e-3/2.24e-2/0.116`, top-1
98 against 97, and 16 of 16 retrieval answers at 8K and 16K tokens, the
same as `strict`. The
plan it
replaced, the arithmetic-recovery composition alone, measured mean/p95/p99/max
KL `3.065e-4/1.785e-3/4.271e-3/7.771e-3` with a bit-identical `prefill_last`
scope; it remains reachable by clearing the composition's selectors after the
binder. On the canonical 12-case protocol the composition moves weighted
prefill at p512/p1024/p4096 from `306.6/331.4/337.2` to
`769.2/932.9/1108.4 tok/s` on the same host, and the 2026-10-14 kernel work
moves it to `1028.5/1276.5/1562.2`. Evidence:
[`current rates and gates`](../../benchmarks/results/2026-10-14-qwen4exp-prefill-hc-gdn-batch/README.md),
[`rates, gates and long-context isolation`](../../benchmarks/results/2026-10-14-qwen4exp-production-f16-composition/README.md),
[`composition gate`](../../benchmarks/results/2026-10-14-qwen4exp-fast-composition-gate-2/README.md),
[`recovery gate`](../../benchmarks/results/2026-09-30-qwen4exp-gdn-multicolumn-gate/gate.json).

**`gguf_q4_k_m` — registered, and it FAILS the numerical envelope.** Its
production plan is the unrecovered composition, and it **fails the calibrated
envelope**: max KL `0.05958` against the `0.05` limit on one
`heldout_general_ja_speculative` row (top-1 unchanged, strict margin `0.9091`,
top-5 overlap `1.0`), `prefill_last` mean KL `1.333e-3` against the `1e-3` limit
(18 rows, max `8.572e-3`), five scope failures, gate status `failed`, with all
1350 dispatches of its own kernel. **This is the composition's result, not a
route's**: an attribution control that pins the GDN prefill owner to the
superseded `qwen4exp_gdn_tiled16_prefill` fails the same five scopes with a
worse tail (max KL `0.06645`, `prefill_last` mean `1.475e-3`) under the
byte-identical strict teacher. The same composition was measured at max KL
`0.054642` on 2026-09-14, and its Conservative Recovery section states the
decision that left this profile unchanged: *"The Q4_K_M profile, model files,
KV ABI and other backends are unchanged."* Evidence:
[`q4_k_m gate`](../../benchmarks/results/2026-09-30-qwen4exp-gdn-multicolumn-q4km/gate.json),
[`attribution control`](../../benchmarks/results/2026-09-30-qwen4exp-gdn-tiled16-control/gate.json),
[`2026-09-14 numerics`](../../benchmarks/results/2026-09-14-q8-prefill-numerics/README.md).

**Artifact-aware automatic quant selection.** Omitted/`auto` quant on
`qwen4_exp_gguf` scans the complete runtime GGUF file set and matches the known
UD-Q4_K_XL tensor-name/type/shape inventory to `gguf_ud_q4_k_xl`. The GGUF
`MOSTLY_Q4_K_M` file-type label is insufficient: the UD artifact uses that label,
and its first shard can contain metadata only. Filenames and vendor strings are
not used to classify the layout. Unknown inventories fail before generator
construction and require an explicit quant. The inventory fingerprint identifies
storage representation, not weight identity or task-quality certification.

Explicit quant choices are preserved, but an explicitly selected
`gguf_q4_k_m` no longer defaults to the failed composition: omitted profile
selects strict, and explicit production falls back to the registered strict
binder and variants. The response profile metadata reports
`fell_back_to_strict=true` and `qualification_failure` with the failed gate's
artifact path. The historical failed composition remains registered only for
diagnosis, not admitted for serving. This is fallback to an existing oracle,
not numerical qualification of a repaired composition.

The Qwen4Exp binder publishes route selectors on its generator and runners,
including disabled values for strict and fallback bindings, without changing
process variables. `profile_ignored_overrides(owner)` snapshots ignored ambient
values as `(ambient_value, bound_value)` pairs for that owner's final binding.
Reports do not share process-global history, and late runners inherit a detached
copy. `selected_prefill_routes(owner)` reports effective WMMA-layer and dense-wide
choices. Experimental harnesses use explicit restoring owner scopes and record
the modified candidate separately; the original manifest does not certify those
overrides.

The recognized UD layout selects the same manifest as explicit
`quant="gguf_ud_q4_k_xl"`. A live C1 BF16/8192-context check on zbook/gfx1151
omitted both quant and execution profile, verified this manifest equality, and
passed one AR and one actual-MTP structured request. This is configuration
coverage, not a numerical or task-quality gate; see
[`2026-10-17-zbook-qwen4exp-default-configuration.json`](../../benchmarks/results/2026-10-17-zbook-qwen4exp-default-configuration.json).
The numerical evidence and task-review limits stated in this section still apply.
No kernel composition was changed by the resolver.


### 2.14 Qwen3.8 UD-Q4_K_M gfx1151 staged long-context verifier decision

Since 2026-11-24, gfx1151 selects the staged dense linear-attention verifier
chain above the full-attention split threshold for the preset-bound UD-Q4_K_M
artifact (`MOSTLY_Q4_K_M` with `gguf_ud_q4_k_m`), the default plain
`mostly_q4_k_m` has had since 2026-09-19. The row-wise c1 route remains the
strict fallback behind `HIPENGINE_GGUF_STAGED_LINEAR_ROWS_LONG=0`. Other
presets, stamps, and gfx1100 keep the row-wise route.

Evidence on the Radeon 8060S with the production profile and BF16 KV, against
the row-wise owner on shared token histories whose scalar chain both routes
advance: 1,800 teacher-forced full-vocabulary rows at 1,022, 1,290, and 4,096
input tokens (36 histories per length, eight held-outs each; the 1,022 probes
all eager). Staged-versus-scalar mean/p95/p99/max KL is
`3.70e-6/3.49e-6/1.14e-4/5.28e-4` with top-1 `100%` in every scope; the
row-wise route is bit-identical to scalar. Eager two- and four-row blocks and
every graph block are bit-identical to scalar decode; only eager three-row
blocks differ. Each route repeated bit-identically. All 52 commit and rollback
cases pass, including 12 graph replays and 36 rejected-suffix variations.

Through the ordinary server, all 72 budget-three responses at 1,290 and 4,096
input tokens matched plain greedy decode token for token, with identical draft
accounting across routes. Pooled output rate at 1,290 input tokens rose from
4.456 (row-wise) and 5.125 (plain) to 5.790 tok/s; at 4,096 it rose from 2.069
to 2.303 tok/s against 2.365 for plain, with post-prefill throughput up from
9.65 to 20.09 transitions/s. The pinned upstream llama.cpp HIP budget-three
suite measured 7.27 and 2.81 tok/s on the same file, so this default does not
close that gap. Evidence:
[straddle and eager-width numerics](../../worklog/entries/20261123T181822.802024Z-lhl-qwen38-ud-staged-default-9d265e.md),
[frozen-history numerics](../../worklog/entries/20261122T223449.726572Z-lhl-qwen38-ud-staged-frozen-logits-d9d621.md),
[transaction ownership](../../worklog/entries/20261122T214209.778587Z-lhl-qwen38-ud-staged-ownership-8ac5f4.md).

### 2.15 gfx1151 planar-Q6 prefill owner at serving rows

Since 2026-11-24, gfx1151 does not F16-stage planar Q6_K prefill at 17–256
rows on the four dense Qwen3.8 Q6 shapes. F16 staging dequantizes the weights
and calls hipBLASLt, which measured 4.1–5.0 TFLOPS on the Radeon 8060S. The
direct BF16 WMMA owners measured 1.1–6.3x faster at every row count from 17 to
256 and are bit-identical to the registered prefill parent and to each other
(156 leaf cells, 0 differing BF16 values). After a 4,096-token prefill,
production and strict decode agreed bit for bit on the two suite prompts where
the staged owner's output differed from strict (62 rows, KL 0). Larger row
counts keep F16 staging. Evidence:
[planar-Q6 prefill owners](../../worklog/entries/20261123T191642.594842Z-lhl-qwen38-ud-q6-planar-direct-prefill-ecc35c.md).

### 2.16 Inkling 2 Mini GGUF production plan (2026-11-26)

Recorded on `inkling2-mini` on 2026-11-26 against the strict-relative gate described in
§6; merged here on 2026-12-11 when the live policy was rewritten.

**Decision.** `inkling2_gguf` resolves an omitted profile to `production` on
`hip_gfx1100` and on `hip_gfx1151` (`gguf_inkling2`). `strict` stays
registered as the exact parent, and `execution_profile="strict"` selects it.
`fast` stays opt-in and is never a default: its Q8-dot decode experts fail
§2.11 on the code category on both backends.

**What the plan selects.** The prompt blocks of `fast` with the decode
arithmetic the gate passed:

| Scope | `production` | `strict` |
| --- | --- | --- |
| Experts of a prompt block of 192 rows or more | `selected_wmma_f16_parts_f32_out` | `selected_tile4_*_f32_f32_out` |
| Block attention with a relative bias | `block_table_waves` | `block_sigmoid` |
| Prefill gate, block controllers, block attention inputs | `block_sigmoid`, `blend_norm`, `clip` | `block`, `host_blend_norm`, `host_clip` |
| Expert activation | `split_activation_device` | `split_activation_host` |
| Single-token gate over a shared input row | `selected_shared_register_fp4_f32_f32_out` | `selected_register_fp4_f32_f32_out` |
| Resident single-token attention | `decode_table_sigmoid` | `split` |
| Every other decode expert scope | the strict F32 kernel | the same |
| Eager decode attention from 513 live keys | `split` | the same |
| Decode | one device-resident visit per token with device routes, recorded once per session and replayed as a whole-token graph | eager |

The decode expert kernels are the strict ones, so a decode token's logits sit
at rounding scale from strict: median KL 1.4e-13 on both hosts. KV storage is
FP32 and the graph policy is `resident_single_token_whole_token_graph`.

**Gate measured** (`scripts/inkling2_profile_gate.py --candidate production`,
clean trees, 687 teacher-forced rows against strict: 672 decode rows and 15
prompt block ends over 25 prompts):

| Host | Tree | Verdict | KL median | KL p90 | Top-1 | Code scope, 48 rows | Artifact |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Radeon Pro W7900 (`gfx1100`) | `cd3b3d69c` | all six gates pass | 1.4e-13 | 6.0e-4 | 99.85% | KL p90 2.0e-12, top-1 100% | [row](../../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-production.json) |
| Radeon 8060S (`gfx1151`) | `f74d87751` | all six gates pass | 1.4e-13 | 4.1e-4 | 99.71% | KL p90 3.8e-12, top-1 100% | [row](../../benchmarks/results/2026-11-25-strixhalo-inkling2-mini-gguf-profile-gate-production.json) |

The other gates pass on both: three bit-stable repeats of every prompt, 25 of
25 requests bit-identical in a fresh process with the schedule reversed, the
public generate route reproducing the captured route token for token, and
the 12 known-answer cases at 9 correct against strict's 9 with the
candidate's generated IDs equal to strict's on all 12. No row is over the
damage line. `long_context` carries the largest KL (p90 4.3e-3 on the W7900
and 4.7e-3 on the Strix Halo), which is where the prompt-block kernels act.

**Measured effect** (`scripts/inkling2_decode_bench.py`, 128 output tokens;
five repetitions on the W7900, three on the Strix Halo):

| Host | Prompt tokens | First token: `production`, `strict` | Decode: `production`, `strict` | 128 output tokens |
| --- | ---: | --- | --- | --- |
| W7900 | 47 | 0.201 s, 0.798 s | 37.8, 14.7 tok/s | the same |
| W7900 | 575 | 1.170 s, 9.856 s | 33.1, 12.8 tok/s | the same |
| W7900 | 2,057 | 4.000 s, 37.509 s | 29.6, 11.2 tok/s | different |
| Strix Halo | 47 | 0.356 s, 0.737 s | 21.5, 12.5 tok/s | the same |
| Strix Halo | 575 | 3.057 s, 9.469 s | 18.3, 9.1 tok/s | the same |
| Strix Halo | 2,057 | 10.585 s, 38.089 s | 17.0, 7.4 tok/s | the same |

Artifacts: W7900 [`production`](../../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-production-default-bench.json) and [strict](../../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-strict-bench.json);
Strix Halo [`production`](../../benchmarks/results/2026-11-25-strixhalo-inkling2-mini-gguf-production-default-bench.json) and [strict](../../benchmarks/results/2026-11-25-strixhalo-inkling2-mini-gguf-strict-bench.json).

Serving on the W7900 at `fb4c81995` (`scripts/inkling2_serve_check.py`:
`hipengine serve` with a 4,096-token context, cache and drafting off, one
37-token prompt with 64 output tokens): a single request takes 1.82 s
against strict's 4.97 s (median of three), and four identical requests
posted together take 11.63 s of wall against 16.77 s, 22.0 against 15.3
output tokens per second in aggregate. The server reports the resolved
profile and manifest on `/v1/models`. Every request on both profiles
returned the same text ([`production`](../../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-serve-production.json), [strict](../../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-serve-strict.json)).

**Consequence, stated because it is product-visible.** After 2,057 prompt
tokens the W7900's 128-token stream differs from strict's, and a sampled
trajectory can diverge earlier. Four concurrent requests do not use the
resident visit: their rows step together through the lockstep eager path
with the strict F32 expert tiles, at 22 tok/s in aggregate where one request
decodes at 37.8. The [campaign plan](../campaigns/INKLING2-MINI-GGUF-EXECUTION.md#6-serve-four-ordinary-streams)
tracks that gap. The server needs `--kv-storage auto` for this model; its
default, `bf16`, is refused by name.

**Rollback.** `execution_profile="strict"` selects the exact parent. Under
`production`, `HIPENGINE_INKLING2_RESIDENT_DECODE=0` returns decode to the
eager path with F32 experts and ordered attention, and
`HIPENGINE_INKLING2_DECODE_GRAPH=0` keeps the resident visit eager. Tests:
`tests/test_gpu_inkling2_production_default.py`,
`tests/test_unit_inkling2_gguf_runtime.py`.

## 3. Profile is orthogonal to model representation

An execution profile selects implementation arithmetic and reproducibility. It
does not silently choose a different model or storage policy.

The following remain explicit, independently reported axes:

- model artifact and revision;
- weight quantization and repacked layout;
- KV storage policy and scale format;
- sampling method and parameters;
- speculative provider, acceptance policy, and draft depth;
- execution profile.

For example, `production + Q4_K_M + BF16 KV` and
`production + Q4_K_M + INT8 KV` are different product configurations. A same-
quant implementation-drift result cannot authorize a Q4-to-IQ4, BF16-to-INT8
KV, approximate-router, or greedy-to-probabilistic change.

## 4. What is exact in every profile

The following are control-plane or ownership semantics. Any mismatch is a bug,
not acceptable numerical drift.

| Surface | Exact requirement |
| --- | --- |
| Request identity | `request_id <-> scheduler slot <-> physical execution row` maps and response routing are correct at every transition. |
| Token ownership | Prompt slices, current token, generated-token accounting, stop handling, and per-request output queues never cross requests. |
| Positioning | Token positions, context lengths, RoPE positions, causal visibility, and graph position publication are correct. |
| Masks | Active, causal, finish, eviction, rollback, sparse-retirement, and verifier-parent masks match the declared scenario. |
| KV metadata | `KVLiveSpans`, block/page ownership, append destination, live count, base offset, token position, eviction, commit, and rollback metadata are exact. |
| Stateful ownership | Conv/GDN/SSM and recurrent-state buffers are indexed by the correct stable request and layer; admission, cancellation, compaction, and width changes cannot exchange state. |
| Graph/dispatch metadata | Resolved profile, variant manifest, graph bucket, row maps, and fallback decision match the declared run. |
| Sampling accounting | Per-request RNG stream/counter, seed ownership, accepted-token count, and speculative transaction accounting are correct. |
| Lifecycle | Allocation ownership, teardown, reclaim, and stale-pointer protections remain exact and leak-free. |
| Failure containment | Contain a recoverable fault to the smallest affected ownership scope the runner can establish. Preserve requests outside that scope; if safe continuation cannot be established, mark the service unhealthy and stop. See section 4.3. |
| Per-request eligibility | Preserve each request's identity, state and implementation capabilities under grouping. Schedule compatible work under explicit resource/fairness/cost policy; report the actual reason for a fallback, not a neighbor's ineligibility. See section 4.4. |

### 4.1 Numerical values that may differ in production

Within the quality budget, `production` may differ from `strict` in:

- BF16/FP16/FP32 intermediate values;
- KV and recurrent **values** produced by the same declared storage policy;
- reduction and split-merge association;
- softmax/PV association;
- fused-expression contraction and compiler scheduling;
- logits and generated IDs at near ties;
- MoE expert choices caused by bounded upstream numerical differences.

The corresponding ownership, valid ranges, finiteness, and scatter/gather maps
must still be correct. Approximate routing that intentionally changes top-k or
prunes route mass is a separate representation/algorithm experiment and is not
a normal `production` implementation-drift optimization.

### 4.2 Isolation versus composition invariance

Production does not promise that c1 and c8 use identical arithmetic. It does
promise isolation:

- replacing a neighbor prompt at the same physical width cannot inject that
  neighbor's data into the observed request;
- permuting rows while preserving the same row-local inputs and width must map
  outputs back to the correct requests;
- inactive rows cannot affect active-row state or KV;
- a width transition may change future floating-point association, but cannot
  lose, duplicate, or transfer authoritative state.

`batch_invariant` adds equality across widths, slot placements, admission order,
and compaction.

### 4.3 Execution failure containment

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
[`tests/test_unit_qwen35_gguf_mtp2_seam.py`](../../tests/test_unit_qwen35_gguf_mtp2_seam.py).

This is fault-class and ownership coverage, not an allowlist of every exception
message or workload permitted to run. Add a reproducer when a new failure is
observed and repair or scope that failure.

**Implemented scope:** the resident GGUF runner's `contain_execution_failure`
claims `none` and `partial` for prefill and decode, and `partial` or
`committed` for a failed speculative cycle, always after synchronizing the
affected runtimes.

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

### 4.4 Per-request eligibility under group execution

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

## 5. Arithmetic-source classification

The source class documents *why* a candidate differs. It does not waive any
whole-model gate.

| Class | Description | Initial profile eligibility |
| --- | --- | --- |
| T0 | Strict/reference arithmetic, including exact fused kernels and layout-only changes that preserve declared output bytes | All profiles |
| T1 | Local implementation drift: contraction, approximate intrinsic, or lower-precision intermediate with unchanged algorithm and representation | `production` after full gate |
| T2 | Association/layout drift: reduction reorder, split-K/online merge, WMMA accumulation order, fused chain reassociation, width-specific arithmetic | `production` after full gate |
| T3 | Representation, algorithm, or decision-policy change: weight/KV quant change, approximate routing, changed speculative acceptance, changed sampling distribution | Explicit experiment/product configuration only; not admitted by the initial campaign |

A candidate declaration must name its class, affected model/layers/shapes,
stateful surfaces, expected performance mechanism, strict fallback, and whether
it can alter downstream discrete decisions.

## 6. Production numerical gate

The initial gate compares the same model artifact, quant, KV policy, prompts,
teacher tokens, and positions under `strict` and candidate `production`.
Generated free-running ID equality is recorded but is not the denominator.

### 6.1 Calibrated production envelope

The 2026-08-16 calibration freezes the initial envelope unchanged. These are
binding automatic-admission limits, not tuning targets:

| Metric over full-vocabulary teacher-forced rows | Requirement |
| --- | ---: |
| Mean KL, production versus strict | <= `1e-3` |
| p95 row KL | <= `5e-3` |
| p99 row KL | <= `2e-2` |
| Maximum row KL | <= `5e-2` absolute ceiling |
| Top-1 agreement | >= `99%` overall |
| Top-1 agreement | >= `97%` in every declared category/shape/transition scope |

The KL limits bind on the complete row set. A declared scope binds on its
top-1 floor only; its mean/p95/p99 KL against the same limits is computed and
reported as `kl_within_global_limits` and listed under `scope_kl_advisories`,
and it localizes drift without deciding admission. The maximum-row ceiling is
a per-row limit, so it holds in every scope whenever it holds globally. This
is an owner decision dated 2026-10-13 UTC: a scope of 18 to 100 rows estimates a
mean or a p95 far more noisily than the 450-row set does, and a candidate
inside every global limit was being rejected on a scope mean 10-20% over a
limit calibrated for the whole set.

**Long prompts are gated against a round-off floor.** The envelope above
was calibrated on prompts of tens to hundreds of tokens. On 2,000-token-class
prompts for `qwen4_exp_gguf` / `gguf_ud_q4_k_xl`, a round-off-class
perturbation (one projection's F32 summation order) measured mean KL
`2.09e-3` against `strict`, the complete F16-operand composition `2.10e-3`,
and single F16 routes `1.6e-3` to `2.3e-3` without adding, so fixed
short-prompt limits cannot separate a defect from round-off at that length
([long-context isolation](../../benchmarks/results/2026-10-14-qwen4exp-production-f16-composition/README.md)).
Since 2026-10-14 (owner request: "implement something that makes sense for
the gate"), a long-prompt gate binds alongside the short suite,
`scripts/qwen4exp_long_context_gate.py`:

- **Round-off floor.** `strict` is rerun on the long numerical prompts with
  one BF16 ulp flipped in one element of one prompt embedding row (the
  smallest change one rounding flip in the BF16 residual stream can make),
  once per seed; each seed is a control arm. The candidate's mean and p95 KL
  against `strict` must not exceed the median control's, its max KL must not
  exceed the largest control max, and its top-1 matches must not be below
  the lowest control's. The measurement is invalid if a control changes
  nothing or its mean KL exceeds `1e-2`.
- **Retrieval.** On 8K and 16K retrieval prompts whose answers are stored in
  the suite (`benchmarks/prompts/qwen4exp-long-retrieval-v1.jsonl`), every
  arm is teacher-forced through the gold answer; the candidate must answer at
  least as many questions as `strict`.
- Candidate repeats must be bit-identical.

The AR batch arm is selected with `--candidate ar_batch --batch-width 1` or
`2`. It prefills each request on the c1 runner, imports the state into distinct
batch slots, and advances every group with genuine N-row `owner.step` calls;
the gate records the composition plan, request/slot/owner map, step-width
histogram, and batch variant manifest. Width 4 is rejected because its live
qualification bound is 2,048 positions, below the 2K-class, 8K, and 16K
fixtures; the gate never lowers context to admit it. A missing width is a hard
error, never a c1 fallback. Batch candidates require at least three repeats and
bind the per-request state/ownership gate plus the batch manifest to the live
profile and source revision.

The short-suite gate, its top-1 floors and task checks still bind. A single
rounding flip measures mean KL `4.5e-3` to `7.7e-3` on the four 2K-2.6K
prompts, so this gate admits drift of round-off size and nothing larger.
Evidence:
[`long-context gate`](../../benchmarks/results/2026-10-14-qwen4exp-long-context-gate/README.md).

**Hair-trigger prompts are adjudicated by the other floors, not by the KL
limits** (owner decision 2026-11-26). Some prompts sit on discrete selections
whose margins are below any arithmetic change: a round-off-class perturbation
of the reference alone (one ulp of the residual stream's format, in one
element of one prompt embedding row) fails the fixed KL limits on that prompt.
Such a prompt is a hair-trigger. The fixed KL limits do not bind on it, and a
candidate is not rejected for failing them there. What binds on a hair-trigger
prompt is the rest of this envelope: top-1 agreement of at least `99%` overall
and `97%` in every declared category, and the KL limits on every prompt that is
not a hair-trigger. A prompt is established as a hair-trigger by the round-off
control above, run on it with at least five seeds and at the probe's row count:
it qualifies when at least one control fails the mean or the max limit; the
controls that change nothing are reported alongside, because a one-ulp change
is often absorbed. Record the candidate's mean and max KL on the prompt next to
the controls' as an advisory, never as the admission decision. Known
hair-trigger prompts and their controls are listed in
[`docs/testing/2026-11-26-hy4-hair-trigger-prompts.md`](../testing/2026-11-26-hy4-hair-trigger-prompts.md).

Rows with KL above `2e-2`
require explicit top-k overlap, strict logit-margin, finite-state, and
applicable task diagnosis even when the absolute `5e-2` ceiling passes; they
are never admitted automatically. Every applicable task/heldout check must pass
its predeclared paired non-inferiority margin. There is no universal task score
and categories cannot compensate for one another.

The calibration used the backend-registered strict GDN route and full logits for
18 prompts/450 teacher-forced rows, with three bit-identical repeats. Native
gfx1151 Qwen3.5 cluster8 passed at mean/p95/p99/max KL
`0.000244/0.000926/0.001562/0.004529` and `99.778%` top-1. Fresh Qwen3.6 K2 and
wave32-tree controls failed at mean/p95/max KL
`0.002005/0.008400/0.152579` and `0.001226/0.006281/0.059872`; wave32-tree still
had `99.111%` top-1, demonstrating why top-1 alone is insufficient. The
historically accepted gfx1100 peer-wave route also failed when transplanted to
current gfx1151 (`0.001319/0.005218/0.073151`, `98.0%` top-1), so its old label
was not grandfathered across backend/current arithmetic. See the compact
[`calibration artifact`](../../benchmarks/results/2026-08-16-execution-profile-threshold-calibration.json).

**Teacher-forced probe row-count standard (September 10, 2026):** the
top-1 bars are rate measurements and need row counts that can resolve
them: a 1-flip-in-60 probe resolves the 99% bar as "zero flips allowed"
(granularity 1.67%) and cannot distinguish a true 0.5% flip rate from 2%.
Screening probes at ~60 rows (prefill + 4 decode steps x 12 cases) are
valid quick passes only when they show ZERO top-1 flips; any flip, or any
promotion evidence, requires a 500-1000-row probe with shared-chain
teacher forcing (the incumbent arm's token chain forced into every arm,
so a flip cannot cascade into incomparable contexts - the calibration
definition). Reference packet: the 996-row R11 probe
(benchmarks/results/2026-09-10-qwen4exp-moe-decode-warp-envelope-996.json),
where the 60-row reading (98.3%, fail) resolved to a true 0.50% flip
rate (pass, all bars with 2.6-4.4x margin).

Historical retained summaries still explain the `2e-2` review and `5e-2`
ceiling: accepted maxima reached about `0.03-0.044`, while known rejected routes
began around `0.059` and extended above `1.0`. Missing raw logits cannot create
new tail evidence or qualify those routes. Mean, tails, category localization,
repeatability, and task behavior remain binding together.

The broad project floor, KL <= `0.05` and top-1 >= `90%` versus a CPU/reference
oracle, remains a useful new-kernel smoke and an outer safety ceiling. It is not
sufficient by itself for the default production profile.

### 6.2 BF16-relative non-inferiority

Where a BF16/full-precision teacher is available, report both:

- strict selected-quant versus BF16; and
- production selected-quant versus BF16.

Production must not consume an unreported additional quality budget. Use paired
prompt/category deltas and confidence intervals where the fixture count permits
it; at minimum report mean/p95/max KL and top-1 deltas by category. This gate
assesses implementation drift, not whether the selected quant is globally
identical to BF16.

### 6.3 Stateful and dynamic scenarios

Every stateful or c>N route must include the applicable matrix:

- c1/c2/c4/c8 fixed batches;
- ragged prompt and decode lengths;
- arbitrary prompt composition and row permutations;
- sparse active masks and retirement;
- delayed arrivals during decode;
- cancellation and reclaim;
- c1<->cN grow/shrink transitions;
- optional compaction;
- page boundaries, ring wrap, eviction, commit, and rollback;
- graph/eager parity and repeated replay.

The strict trajectory supplies teacher tokens so all profiles are compared at
identical contexts. Free-running divergence is a diagnostic, not a substitute
for this comparison.

### 6.4 Sample size: which gates a reduced run may judge

The envelope in 6.1 mixes two kinds of statistic, and they do not survive a
reduced protocol equally. Any run smaller than the declared full protocol - a
screen, a bisection probe, a smoke arm - may report every metric but may
**decide** only the continuous ones.

**Rate gates cannot be judged by a reduced run.** Top-1 agreement is a
proportion tested against a fixed limit, and a scope whose true miss rate sits
at the `1%` limit fails the `>= 99%` test roughly 40-48% of the time at *every*
sample size from 132 to 1548 rows. That is inherent to testing a rate against
the value it equals; it does not improve with more rows, and the canonical
fixture caps at 12 cases x 129 transitions = 1548 rows, so no larger run is
available to buy the power back. The per-scope `>= 97%` floor is sharper still:
at 132 rows split across four categories, 33 rows per category means a *single*
miss scores `32/33 = 0.9697` and trips the floor on its own.

This is not hypothetical. A 132-row screen of Qwen4Exp layers 32-47 returned
`FAIL` on the per-scope floor for a scope the full 1548-row gate had already
certified at top-1 `0.99677`
(`benchmarks/results/2026-09-16-q8-wmma-dense-prefill-layers-gate/`). One miss
in one category was enough.

**Continuous gates survive a reduced run, but the screen-to-full ratio is not a
constant.** Mean and p95 KL are averages over rows rather than counts of
threshold crossings, so they are estimable from a screen. They are not a fixed
multiple of the full-arm value. Measured across four control scopes in that
campaign:

| Scope | Screen mean KL | Full mean KL | Full / screen |
| --- | ---: | ---: | ---: |
| 32-47 | `4.916e-5` | `5.808e-5` | `1.181` |
| 28-47 | `8.606e-5` | `9.342e-5` | `1.086` |
| 20-47 | `4.986e-4` | `2.527e-4` | `0.507` |
| 16-47 | `6.728e-4` | `3.796e-4` | `0.564` |

The ratio spans `0.51` to `1.18` and it moves with scope depth, so a screen
read through any single correction factor will be wrong in one direction or the
other. Both deep control points sit near a half, so the low end of the interval
rests on two independent scopes. Applying the shallow-scope factor of `1.15` to the 20-47 screen would
have predicted `5.7e-4` against an actual `2.5e-4`, overstating the value by
2.3x and wrongly implying that neighbouring scopes were out of range.

Rules for any reduced run:

1. Decide on mean and p95 KL only. Report top-1 as a raw miss count with an
   interval, never as a pass/fail.
2. Treat the screen-to-full ratio as an **interval** derived from every control
   point available, not as a single factor. A screen decides only when the
   whole interval falls on one side of the limit: it passes when
   `screen x ratio_max <= limit`, it fails when `screen x ratio_min > limit`,
   and it is **inconclusive** in between. An inconclusive screen orders a scope
   for a full arm; it does not rule it out.
3. Include at least one **control scope** whose full-gate verdict is already
   known, in the same batch, and prefer controls near the depth being screened.
   A screen batch without a control cannot be interpreted at all.
4. Never admit a profile on a screen. Admission requires the full protocol,
   because admission depends on the rate gates a screen cannot judge.

Screens are reliable for **ordering** scopes - mean KL was monotone across all
seven scopes measured in that campaign - and unreliable for predicting a full
arm's value. Use them to choose which full arms to run and in what order.

The reduced protocol is for *bracketing* a boundary so the full protocol is
spent once, on the winner - the same two-tier rule `benchmarks/HARNESSES.md`
applies to capacity probes.

### 6.5 Determinism and task quality

A retained production manifest must:

- repeat identically for at least three fixed-seed runs with the same manifest
  and execution schedule;
- remain finite at every recorded layer/state/logit boundary;
- pass the complete multi-category prompt suite and applicable heldouts;
- pass task-specific checks such as code execution/tests, structured-output
  parsing, retrieval/long-context checks, multilingual scoring, or agent-tool
  schema validation when the product path claims those capabilities; and
- show no material task-level regression versus strict under a predeclared
  paired criterion.

A route cannot compensate for a failed category by averaging it with easier
categories.

## 7. Strict and batch-invariant gates

### 7.1 Strict

Strict remains the primary bug-localization oracle. New fused/ported strict
variants require their declared exact or parent-parity RED test, the CPU/
reference correctness floor, and the expected kernel trace. A strict fallback
must remain registered for every production composite.

Strict guarantees are scoped to the declared model/quant/KV/backend and fixture.
An external engine using a different arithmetic implementation is a comparison
oracle, not the definition of hipEngine strict bytes.

### 7.2 Batch invariant

The batch-invariant gate holds one request's prompt, sampler configuration, and
seed fixed while varying:

- physical slot;
- neighbor prompts and neighbor lengths;
- supported batch width;
- admission order and delay;
- cancellation/retirement of peers; and
- compaction timing.

The request's generated IDs and declared returned probabilities/logits must
match according to the public API contract. Metadata and ownership are exact.
Performance is reported as the reproducibility tax versus production; no
minimum speedup is required.

## 8. Registry and runtime architecture

Execution profile is a selector over the existing
`(backend, layer, quant, variant)` registry, **not a fifth registry axis**.

At model/session construction, the public profile resolves to an immutable
variant plan containing:

- profile name and schema version;
- backend/model/quant/KV identities;
- selected variant per layer/shape bucket;
- strict fallback per selected production variant;
- graph bucket policy;
- calibration/evidence artifact identifiers; and
- a stable manifest hash.

Dispatch and graph capture consume the resolved variants. Engine/model hot
paths must not grow `if profile == ...`, `if backend == ...`, or
`if quant == ...` branches. Experimental environment variables may select a
candidate while it is under test, but retained behavior must be available
through the public profile/variant plan and recorded in logs and artifacts.

For public profile selection, missing or uncertified production variants retain
the registered strict fallback. This protects the advertised profile guarantee;
it does not prohibit explicitly selecting an implemented candidate for the
evaluation in section 1.1. Record that selection and its evidence status rather
than presenting it as certified. Routine workload variation within an
implementation's declared domain does not require a new certificate per shape.
Unsupported batch-invariant scenarios either use a fallback that preserves the
requested composition guarantee or reject clearly; they do not silently run
production arithmetic.

The public selectors are `LLM(..., execution_profile=...)`, server
`--execution-profile`, and `HIPENGINE_EXECUTION_PROFILE`. Resolution is a
cold-path plugin registry keyed by model/backend/quant/profile. Every plan names
real `(backend, layer, registry_quant, variant)` keys; resolution verifies the
selected and strict-fallback keys are registered before constructing the model
plugin's profile-specific factory or invoking its binder. Production and
batch-invariant plans may override only a subset of strict scopes; absent scopes
are written into the manifest as strict selections. Captures bind to the
resulting immutable manifest hash.

Profile plans select registered variants; the generic factory API does not
validate GGUF artifacts or manage factory side effects. Model loading owns
storage and consumer compatibility checks. Numerical evidence remains specific
to the model, quantization, workload and backend on which it was obtained; a
matching registry key alone does not extend that evidence to another artifact.

Existing GGUF binders write process-wide environment settings. Use one profile
per model-owning process; switching between models/profiles in one process is
not an isolation guarantee. Initial UD bring-up uses the unnamed existing path
(`execution_profile=None`) in a fresh process without production-profile
overrides. Named production-profile qualification is a later numerical gate,
not a prerequisite for implementing the missing formats. See
[UD-QUANTS.md](../campaigns/UD-QUANTS.md) for the bring-up scope.

During migration, omitting the selector bypasses the profile-plan registry and
preserves the incumbent package behavior. An explicit selector never falls back
to that unclassified route: without a registered strict plan it errors, and
without a certified production/batch-invariant override it constructs the
registered strict plan while reporting `fell_back_to_strict`.

## 9. Evidence and promotion

Every profile-sensitive artifact records:

- execution profile and profile-schema version;
- variant-manifest hash and selected/fallback variants;
- backend, hardware, software stack, model hash, quant, and KV policy;
- workload shape and dynamic scenario schedule;
- prompt-suite and heldout hashes;
- teacher source;
- mean/p95/p99/max KL and top-1 by category/shape/transition;
- finiteness, metadata, isolation, determinism, graph/eager, and lifecycle
  verdicts;
- task-quality verdicts;
- exact command and performance metrics; and
- whether generated-ID equality is binding or diagnostic for that profile.

Promotion evidence names the tested shapes, backend and relevant implementation
regimes/transitions; it must not be rewritten as an exhaustive request allowlist.
A concrete failure at one width or context requires a scoped repair or exclusion
that the artifact explains. Untested points are reported as untested, not failed.
A focused diagnostic may reproduce a known failure; normal serving must not
silently select the known-bad path. No benchmark prompt, token ID, or heldout
result may be hardcoded into selection.

## 10. Automatic rejection

The following disqualify a production promotion or claim. At runtime, an
observed failure must trigger the appropriate scoped rejection, repair or safe
fallback. A fallback after state mutation requires section 4.3 recovery first;
selecting strict arithmetic cannot repair corrupted ownership or device state.
Missing evaluation alone does not prohibit running the evaluation.

1. request/slot/token/position/mask/KV/state-ownership mismatch;
2. state contamination from a neighbor or inactive row;
3. invalid commit, rollback, eviction, or sampler accounting;
4. NaN/Inf or nondeterminism under an identical schedule;
5. any binding category/shape/transition threshold failure;
6. task-level material regression;
7. missing strict fallback or unrecorded profile/variant provenance;
8. a claimed performance improvement without the same-suite quality packet;
9. prompt-, token-, or candidate-specific benchmark gaming;
10. terminating requests outside the established affected ownership scope,
    closing the service despite an established safe recovery, or continuing on
    uncertain device/shared-owner state after a failure; or
11. propagating a neighbor's ineligibility into another request, concealing the
    actual request or scheduling reason, or rejecting an implemented compatible
    path solely because its exact workload lacks prior benchmark evidence.

A failed threshold is not fixed by relabeling a bug as numerical relaxation.
Budgets move only through an explicit policy decision backed by calibration
and task evidence.

## 11. Related documents

- [`PRODUCTION-ACCURACY-POLICY-REVIEW-2026-08-31.md`](../reference/PRODUCTION-ACCURACY-POLICY-REVIEW-2026-08-31.md) — dated evidence review of the frozen cutoffs, calibration limits, practical impact, excluded performance, and recalibration triggers; it does not change this normative policy.
- [`PRODUCTION-NUMERICS-CAMPAIGN.md`](../reference/PRODUCTION-NUMERICS-CAMPAIGN.md) — active
  implementation, calibration, historical-recovery, and c1/cN campaign.
- [`RELAXED.md`](RELAXED.md) — historical relaxed-mode inventory and provenance;
  no longer the normative public-profile policy.
- [`TESTING.md`](../TESTING.md) — concrete test tiers and fixtures.
- [`BENCHMARK.md`](../BENCHMARK.md) — performance protocols and artifact rules.
- [`CONCURRENCY.md`](CONCURRENCY.md) — serving scenarios and ownership gates.
- [`KERNELS.md`](../KERNELS.md) — kernel fallback, lineage, and trace requirements.
