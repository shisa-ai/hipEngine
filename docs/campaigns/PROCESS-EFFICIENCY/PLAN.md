---
status: current
owns: Implementation plan for performance linting and engineering efficiency checks.
---
# PLAN.md — hipEngine engineering efficiency and performance linting

**Date:** 2026-11-28  
**Status:** Implementation plan for coding agents  
**Working name:** `perflint` (use an existing equivalent name/interface if one exists)  
**Primary objective:** Get from a requested feature or performance hypothesis to a correct, efficient, publicly usable implementation with less agent rework, fewer GPU-hours, and fewer human interventions.

> Build a feedback system, not a permission system. Catch bad implementation shapes early; automate checks that machines can perform better than agents; make the smallest correct fix; preserve the ability to experiment and to explicitly select supported execution paths.

## 0. Instructions to the implementing agents

This is a build plan, not a request to write another plan. Inspect the current tree, resolve overlap with existing infrastructure, then implement the smallest useful vertical slice. Continue through the phases in dependency order. Do not stop after producing schemas, policy documents, a detector framework without detectors, or synthetic examples without a real production-path run.

- Follow the current human directives, `AGENTS.md`, numerical execution profiles, and existing test/worklog conventions. This plan supplements those contracts; it does not redefine arithmetic tolerances, product defaults, or decision authority.
- Reuse the existing `audit/`, benchmark harness, kernel registry, profiling wrappers, test selection, worklogs, and evidence evaluators. Prefer extending a current owner to introducing a second owner or a new top-level package. Names and paths in this plan are proposals, not requirements to duplicate working tools.
- Keep reference implementations, diagnostic modes, and experiments available. A reference path need not satisfy production efficiency targets. An explicit request for a supported route is not invalid merely because a measurement is missing or unfavorable.
- Prioritize actual product routes, especially warmed decode, native batching, prefill, state/KV management, expert dispatch, and sampling. Start with a dense route that is easy to reproduce on available hardware; add MoE and additional backends incrementally.
- Use CPU-only fixtures for parsing, linting, and verdict tests. Use actual GPU execution for claims about GPU behavior. Never substitute a mock for evidence about a real execution path.
- Implement in small reviewable units. Use existing immutable worklog entries for commands, results, and decisions. Report unsupported collectors as `unavailable`, not as zero cost or a failure of the engine.
- Do not wait for human permission to make ordinary reversible implementation decisions within scope. Ask only for a decision that genuinely changes product intent, access, or an irreversible operation. If GPU resources are unavailable, finish CPU-verifiable work and clearly mark GPU verification pending; do not invent measurements.
- Do not overwrite an existing architecture `PLAN.md`. Integrate this as an implementation subplan at an appropriate location (for example, `docs/PERFLINT-PLAN.md`) if that filename is already owned. Preserve existing unrelated plans.

### 0.1 What success looks like

An agent changes batching, a kernel, or a hot path. Before committing to an extended tuning campaign, it can run one cheap command and see:

1. Whether the changed production route actually executed and the relevant numerical/ownership contract passed.
2. Whether independent work is being serialized, unnecessarily moved, materialized, allocated, repacked, synchronized, or orchestrated through Python.
3. How counts and bytes scale with request width, context length, prefill length, and layer count where applicable.
4. The parent/candidate difference, actual affected phase, evidence location, and the cheapest next experiment or fix.
5. Which tests cover the changed operation and which established performance lessons apply.

Over time, real historical mistakes become reusable regression tests, detectors, and agent-replay cases. The system is itself measured for cost and usefulness. No detector is rewarded merely for finding more things to complain about.

## 1. Scope and non-goals

### In scope

- A thin orchestration interface for source, runtime, compiled-kernel, scaling, and evidence checks.
- A deterministic warm-path operation census and attributable before/after structural deltas.
- Cheap, operation-aware detection of serial execution, traffic amplification, and non-native data-plane work.
- Integration with current numerical contracts, actual route observations, and impact-derived test selection.
- A small versioned detector catalog with historical examples, fixtures, negative controls, and explicit applicability.
- Automatically populated task preflight and closeout summaries, with human/agent input reserved for decisions the tools cannot infer.
- Historical incident mining, rule minting, targeted performance mutations, and model/harness replay evaluation after the core works.

### Explicit non-goals

- A new numerical evaluator, independent kernel registry, benchmark scoreboard, universal profiler, CI service, or product capability admission system.
- Mandatory certificates, benchmark fingerprints, model-name allowlists, extra approval flags, or permanent fallback to a slower route because lint evidence is missing.
- Perfect static complexity inference, universal GPU optimization, or exhaustive symbolic dependence analysis.
- Rewriting Python control-plane code merely because it is Python. Eliminate material overhead, not a language by decree.
- Maximizing occupancy, fusing every kernel, forcing WMMA/vectorization, banning all serial work, or requiring maximum parallelism regardless of shape and actual costs.
- Running the entire GPU matrix on every edit; making simple fixes more expensive than the mistakes the system prevents.
- Automatically rewriting code or changing product defaults based on a heuristic finding.

## 2. Phase 0 — Inventory and integrate

**Deliverable:** A concise checked-in integration map plus the first real implementation task, not another architecture document.

- [ ] Identify existing owners of kernel/variant registration, operation metadata, native dispatch, buffer allocation, HIP/CUDA wrappers, JIT/load paths, graph replay, route telemetry, benchmark evaluation, test discovery, optimization loops, and worklog capture.
- [ ] Inspect `audit/`, `scripts/`, `benchmarks/`, `tests/`, `hipengine/`, CI, and any active optimization harness. Locate already-existing detectors, validators, roofline collectors, trace parsers, and reusable counter facilities.
- [ ] Read the applicable sections of `AGENTS.md`, `docs/TESTING.md`, `docs/EXECUTION-PROFILES.md`, `docs/RDNA3-TUNING-GUIDE.md`, `docs/LESSONS-LEARNED.md`, benchmark documentation, and the existing architecture plan. Resolve actual current paths in the checkout.
- [ ] Map each proposed capability to `reuse`, `extend`, `new`, or `defer`, with the existing owner and file path. Delete duplicate proposals rather than implementing both.
- [ ] Select a pinned, runnable parent revision and a real production route with existing correctness evidence. Identify the available hardware and model assets. Capture a short uninstrumented baseline and an instrumented smoke run once the collector exists.
- [ ] Identify one known bad historical change or realistic mutation for serial batching, one for an unnecessary transfer, and one for repeated warm-path overhead. Find a corresponding fixed/legitimate control for each.
- [ ] Check which parts can run CPU-only and whether existing ROCm/LLVM tools are supported on each host. Avoid adding a mandatory external dependency just to parse a trace.

Do not spend more effort inventorying than needed to begin the first slice. Unknown optional integrations may be marked for later verification. If an equivalent system already exists, extend it instead of implementing this plan literally.

### Suggested ownership (adapt to the actual tree)

| Concern | Existing owner to reuse | New work only where missing |
|---|---|---|
| Operation/variant identity | Kernel registry and dispatch metadata | Optional axes/reuse annotations |
| Numerical and ownership verdicts | Execution-profile evaluator and test harness | References to verdicts, not new thresholds |
| Benchmark timing and workloads | Existing benchmark harness and results schema | Structural counter capture and comparison |
| Static and binary analysis | Existing audit tooling | Focused rules and LLVM metadata adapters |
| Runtime observations | Native wrappers, existing trace/profile collectors | Missing counters and correlation IDs |
| Test selection | Existing discovery, kernel-family tests, guard matrix | Changed-operation impact mapping |
| Experiment history | Worklogs and campaign artifacts | Compact incident/experiment index |
| CLI/CI | Existing scripts or audit entry point | One coherent command surface |

## 3. Architecture: one thin pipeline

```text
Task / changed files / requested metric
          |
          v
  impact + existing operation/route metadata
          |
          +--> cheap source checks + applicable test selection
          +--> compiled resources (if a kernel changed and a build exists)
          +--> production-path smoke + existing numerical verdict
          +--> warmed execution census / focused scaling probes
          |
          v
  shared observation records + independent rule evaluator
          |
          v
  concise parent/candidate report + suggested next experiment
          |
          +--> current worklog and benchmark artifacts
          +--> optimization harness (invalid evidence is not a win)
          +--> historical regression fixtures / replay tasks
```

The analysis layer consumes observations. It must not be imported by product capability/dispatch policy. Production code may expose lightweight observability hooks; it must not read historical lint reports to decide what it can execute. Keep tracing off by default except for existing diagnostics or explicit analysis invocations. Prefer existing observation channels, or bounded counters over per-event Python callbacks. No extra synchronization is allowed solely to count a dispatch or copy in normal operation.

### 3.1 Command surface (illustrative, not a second CLI if one exists)

```bash
# Cheap and usable without a GPU; inspect local edits relative to a base
perflint diff --base HEAD --format text

# Automatically propose relevant tests, checks, and probes
perflint preflight --base main --target decode --route <existing-route-id>

# Capture a focused real workload using the existing benchmark runner
perflint capture --scenario <existing-scenario-id> --output run.json

# Analyze an existing profile/trace without rerunning GPU work
perflint trace --input <trace-directory> --output observations.json

# Inspect the actual compiled code object for affected kernels
perflint kernels --arch gfx1151 --input <code-object>

# Compare compatible independently recorded runs
perflint compare --base parent.json --candidate candidate.json

# Evaluate scaling from existing runs; do not launch a full matrix implicitly
perflint scaling --input <run-directory> --axis batch_width

# Show evidence, minimal fix, and fixtures for a rule
perflint explain PERF003
```

Substitute actual project interfaces and scenario syntax. `diff` must support uncommitted work, staged changes, and a selected base; use a merge base for PR comparison if appropriate. Report unsupported modes explicitly. Make commands safe to run in a worktree without mutating source, resetting changes, downloading models, or reserving GPUs implicitly. Provide text and machine-readable JSON from day one. SARIF is optional after the basic output works.

### 3.2 Exit status and verdict semantics

Keep tool execution status distinct from engineering conclusions. Suggested CLI exit status: `0` for completed analysis including advisory findings; nonzero for malformed input/tool failure; a separate explicit mode for established blocking contract failures in CI. Document the chosen mapping. A profile/capture that cannot run due to missing hardware is an unavailable check, not proof of correctness or a new product gate.

Separate these dimensions:

| Dimension | Values / meaning |
|---|---|
| Evidence collection | `observed`, `partial`, `unavailable`, `not_applicable`, `error` |
| Measurement validity | `valid`, `invalid`, `unknown` (existing numerical/route/workload provenance) |
| Finding kind | `contract_violation`, `structural_regression`, `opportunity`, `measurement_issue` |
| Confidence | `proven`, `strong`, `heuristic`, `unknown` |
| Disposition | `fix`, `investigate`, `accept_tradeoff`, `not_applicable`, `defer` |

Only existing binding correctness/API/ownership requirements or explicitly adopted, demonstrated regression contracts can fail required checks. Advisory performance findings never decide runtime capability. `invalid` or `unknown` performance evidence cannot substantiate a speedup or select an optimization winner; it does not forbid running the candidate. A valid slower experiment is a useful negative result, not a correctness failure.

## 4. Evidence model and provenance

Extend existing schemas if they can express these fields without ambiguity. Use a small versioned schema, with raw event records kept only when needed. Avoid serializing a full tensor, raw private prompt, or entire profile into each worklog. Machine-generated records, not prose, supply the facts.

| Record | Required information |
|---|---|
| Run identity | Schema version, run ID, commit/base SHA, dirty-tree/build fingerprint, command/config, collector versions, timestamps |
| Environment | Hardware/architecture, driver/runtime/compiler versions, relevant clocks/power/concurrency, quantization, artifact identity for comparison only |
| Scenario | Public/native entry point, profile, workload dimensions and shape, requested/actual route and fallback reasons, phase, warmup and measurement boundaries, graph/eager mode, concurrency |
| Work accounting | Requested and completed work; actual input/output positions, useful accepted/generated tokens, speculative draft/verify work, padding, active rows/heads/experts, where applicable |
| Correctness | Reference to current numerical/ownership verdict; oracle and fixture IDs; actual execution evidence; failures and unmeasured requirements |
| Structural observation | Metric ID, integer/count/bytes/time value or null, unit, scope, phase, operation/region, observed vs estimated method, aggregation, coverage, collector |
| Comparison | Compatible run IDs, differences/ratios, uncertainty and comparability reasons, changed operation/route, affected phase |
| Finding | Stable rule ID, version, kind, confidence, severity/impact, evidence references, actual source/operation location if known, baseline delta, applicability and suggested next action |

Example (illustrative, not a benchmark result):

```json
{
  "schema_version": 1,
  "run_id": "example-run",
  "phase": "decode",
  "region": "native_step",
  "route": "example-route",
  "work": {"logical_steps": 8, "active_rows": 4, "published_tokens": 32},
  "observations": [
    {"metric": "hip.kernel_launch_api_calls", "value": 1120, "unit": "count", "method": "native_wrapper", "coverage": "partial"},
    {"metric": "gpu.actual_dispatches", "value": 1120, "unit": "count", "method": "activity_trace", "coverage": "observed"},
    {"metric": "device_to_host.intermediate_bytes", "value": null, "unit": "bytes", "method": "unavailable", "coverage": "unavailable"}
  ],
  "measurement_validity": "unknown"
}
```

Do not treat a missing metric as `0`. Distinguish host launch API calls, graph submissions, and actual device dispatches; graph replay may collapse host API calls without reducing actual GPU work. Correlate async operations by request/step/region/stream IDs or existing trace correlation facilities. Avoid double-counting nested wrappers and profiler events; declare which collector owns each metric. Attribute shared batch work to the batch, not once to each request. Keep both batch-level and per-useful-output normalization. Peak capacity is not allocation traffic; logical byte traffic is not measured DRAM traffic.

### Comparability and validity checklist (computed, not self-certified)

- [ ] Parent and candidate identify their actual source, build, kernel binaries, configuration, and model data. Dirty edits are represented; stale library detection is active where feasible.
- [ ] Compare matching model/quantization, execution profile, hardware class, relevant workload/shape/phase, sampling and context policy. Explicitly mark intentional differences (e.g. AR vs MTP) and use comparable useful work denominators.
- [ ] Observe the changed route, not merely a requested option, symbol name, or report written by the implementation agent. Record a fallback and its reason if encountered.
- [ ] Apply the existing profile-specific numerical and exact ownership contracts. Finiteness and workload accounting pass. Do not require token-ID equality for a production profile where that is not the established contract.
- [ ] Use independently observed work accounting to rule out skipped experts/rows, truncated outputs, padding artifacts, and other reduced-work wins. For legitimate algorithm changes, compare the required semantic workload, not identical physical operation counts.
- [ ] Separate prefill, decode, verification, cold start, warmup, queueing and publication where meaningful. Compare the phase actually affected; record end-to-end effects as appropriate.
- [ ] Do not compute a definitive delta from incompatible, missing, or differently instrumented measurements. Give the reason and the cheapest way to obtain comparable evidence.

## 5. Phase 1 — Warm-path execution census (first vertical slice)

This is the highest priority. Most of the suspected preventable failures should be visible with a few counters before a profiler campaign. Implement the cheapest collectors first; reuse existing native wrappers and existing benchmark hooks. If there is no single native owner, instrument the known boundaries, report coverage, and fill gaps when their importance is demonstrated.

### 5.1 Counters and regions

Instrument warmup separately from the measured region. Start with a fixed, warmed decode shape and a prefill case. Include variable request/admission shapes later. Aggregate by phase and step/region; operation-level attribution is useful when cheap.

| Metric family | Minimum useful observations | Steady-state expectation (not a universal gate) |
|---|---|---|
| Python/native | Compute FFI entry count, coarse Python execution time, per-layer/row loops where observable | Coarse submission boundary; no tensor arithmetic in Python for production GPU paths |
| Launch/graph | Host launch calls, graph launches/captures/instantiations, actual dispatches when traced | No needless per-row or per-token replay/capture overhead |
| Sync | Device, stream, event, blocking copies and host waits, reason/site | No gratuitous synchronization; necessary dependency and publication waits allowed |
| Copies | H2D, D2H, D2D, peer/managed and host memcpy where observable; bytes and count | No intermediate host round trips; legitimate input/output/control traffic separated |
| Memory | Allocation/free count/bytes, pool growth, peak live bytes, per-layer/workspace ownership | Reuse buffers after warmup; no routine weight or scratch reallocation |
| Build/load | Compilation/JIT calls, version probes, library loads, symbol/FFI binding construction, cache misses | Zero invariant work during fixed-shape warm steady state |
| Transform | Pack/repack, full dequantization, layout conversion, buffer clearing and metadata construction when measurable | Precompute invariant work; avoid repeat conversions |
| Model work | Actual rows, input positions, active experts where observable, draft/verify/accepted tokens, cache writes | Semantic work and ownership match the workload |
| Lifetime | Streams/events/buffers opened/closed, child processes and timeouts where relevant | No monotonic resource growth across create/use/close or profiler runs |

Separate intermediate tensor traffic from required outputs (`logprobs`, requested diagnostics, token IDs), initial uploads, metadata, and explicit host/CPU reference paths. A D2H transfer of four bytes for a required token is not equivalent to a full-vocabulary logits transfer for sampling. On unified memory distinguish explicit copies, page migration/coherency, host dereference, and observed DRAM traffic. Do not claim zero data motion from absence of `hipMemcpy` calls.

### 5.2 Implementation approach

- [ ] Extend existing wrapper or profiler facilities with cheap integer counters and region correlation; no per-dispatch allocation, logging, or Python callback. Use thread-/stream-local accumulation or existing trace machinery when necessary.
- [ ] Define measured windows, reset/snapshot semantics, aggregation, warm/cold categories, and concurrent-request attribution. Test overflow, zero-length runs, multiple streams, and exception cleanup.
- [ ] Implement a bounded, optional trace adapter (ROCm profiler/HIP APIs/ROCTx, as available). Use tool discovery and version-specific parser fixtures; verify flags on the installed tools rather than assuming universal support.
- [ ] Keep ordinary timing runs uninstrumented if instrumentation changes timing. Use separate comparable instrumented runs for structural evidence; document overhead, counter coverage, and trace mode. Never add a sync inside an async hot loop for measurement convenience.
- [ ] Hook actual public product entry point(s) into existing benchmark invocation. Confirm route engagement using actual observed native execution, not just the selected route name.
- [ ] Print compact parent/candidate differences and the top actionable findings. Link full evidence by run ID and location. No duplicate wall of logs.
- [ ] Reuse the existing test runner and immutable worklog output. Save large traces outside Git per project conventions; retain compact summaries/provenance.

### 5.3 First-slice acceptance

- CPU-only tests parse trace fixtures, validate observation schema, preserve `null` for missing metrics, aggregate correctly, and reject incompatible comparisons.
- An actual production-path GPU run demonstrates at least native submissions or actual dispatch counts, host sync calls, copy bytes/counts, allocations, and build/load counts (or explicitly names unavailable collectors). Warmup is excluded; actual route and correctness references are present.
- A before/after run or equivalent injected mutation produces an obvious report for (a) serial batch execution, (b) intermediate host transfer, and (c) per-step initialization/allocation. The repaired path or legitimate control does not yield the same actionable finding.
- Normal uninstrumented inference does not acquire an audit dependency, require a benchmark artifact, or change dispatch behavior. Demonstrate this with a test or real route comparison.
- Measure instrumented vs uninstrumented cost and cleanly disable expensive collectors. If only CPU verification is possible now, record the exact GPU command and mark this milestone partial, not complete.

### Example report (synthetic, for UX and tests only)

```text
PERFLINT  decode / production / width=4  [parent -> candidate]
Correctness: PASS (existing profile verdict) | route observed: YES
Work: 4 useful tokens/step; comparable fixed-shape runs

                              parent     candidate    delta
Native compute entries/step         1            96      +95
Actual GPU dispatches/step        140           560     +420
Device-wide syncs/step              0             4       +4
Steady-state allocations/step       0            12      +12
Intermediate D2H bytes/step         0        262144  +262144
Compiled private scratch            0 B          64 B (per work-item)

PERF003 strong: independent rows appear serialized; launch counts scale with width.
  Check: operation owner / per-row submission loop; run widths 1,2,4.
PERF004 proven: tagged intermediate logits transferred to host and returned.
  Check: existing device sampler/operation owner; remove round trip if semantics allow.
PERF006 proven: temporary allocations occur after warmup.
  Check: reuse existing scratch/workspace pool.

Do not tune kernel ISA before assessing these higher-level costs.
Advisories do not restrict product execution.
```

## 6. Rule catalog — what to detect

Implement high-signal rules in the order indicated. Each detector must state whether it sees a fact, an estimate, or a suspicion. Source patterns are leads, not proof of dynamic behavior. A meaningful rule has an applicable scope, actionable fix, and negative controls. Reuse existing rule IDs if necessary; do not create aliases for identical checks without a reason.

### 6.1 Priority A: structural failures detectable early

| ID | Engineering default | First automated detection | Legitimate cases / caution |
|---|---|---|---|
| PERF001 | Parallelize independent GPU axes | AST/registry axes vs launch geometry; grid scaling; one-thread loop suspects | Small control operations, actual dependence, small shapes |
| PERF002 | Cooperate within wave/workgroup where worthwhile | Single-lane reductions; large loops independent of lane index; lane activity/compiled code | Tiny reductions, serial finalization, strict arithmetic contract |
| PERF003 | Batch at native operation boundary | Batch-width sweep of submissions, syncs, row work and logical weight reads; loop-over-launch AST | Ragged groups, chunking, deliberate memory cap, measured crossover |
| PERF004 | Keep intermediate tensor data device-resident | Tagged D2H/H2D round trip, host tensor calls, trace correlation | Required API output, diagnostics, explicit CPU reference, measured control-data tradeoff |
| PERF005 | Native coarse-grained data plane | Python/FFI per-layer or per-row scaling, Python math hotspots, native entry count | Efficient control plane and publication; low-cost native library calls |
| PERF006 | Reuse allocated/initialized resources | Warm allocation/free, JIT/load/probe/symbol-resolution counts | First use of shape, pool growth, recovery, deliberate resource limits |
| PERF007 | Synchronize only for necessary dependencies | Device sync, blocking copy, per-op host wait; dependency/timeline comparison | Ownership, output readiness, error recovery, profiling only |
| PERF008 | Amortize resident weights/shared operands | Logical weight read estimates versus row/tile reuse and counters | Cache effects, quant/route constraints, tile duplication, measured small-batch choice |
| PERF009 | Avoid unnecessary intermediate materialization | Large allocate-write-read chains, trace/buffer lifetimes, traffic model | Multiple consumers, spill/occupancy tradeoffs, explicit reusable cache |
| PERF010 | Pack invariant data once | Repeated repack, dequant, layout transforms or metadata generation inside warm region | New weights/shape, invalidation, deliberate memory versus compute tradeoff |
| PERF011 | Reuse existing operation owner and best applicable kernel | Registry/dependency diff, duplicate dispatch/implementation candidates; comparative experiment | Different semantic contracts, new architecture, evidence-backed specialization |
| PERF012 | Optimize material costs | Critical path, target engagement, upper bound and cheap falsification probe | Broad infrastructure work or genuine future scaling objective |
| PERF013 | Inspect compiled code, not source alone | Resource deltas, scratch, ISA vector/dot/WMMA instructions and grid/residency estimates | Different algorithm/shape, profitable resource tradeoff, unsupported disassembler |
| PERF014 | Measure actual production route and phase | Existing route telemetry and phase ownership, no fallback masquerading as candidate | Explicit microbenchmark; label as such, do not claim product improvement |
| PERF015 | Compare to strongest applicable baseline | Parent/current best route with equivalent workload and profile | Research comparison to a reference, labeled separately |

### 6.2 Priority B: additional cheap footgun detectors

| ID | Detector | Evidence / smallest useful test |
|---|---|---|
| PERF016 | KV append/relocation amplification | Sweep context with fixed appended work; report copied bytes and page movement, not attention reads |
| PERF017 | Duplicate weight/state residency | Allocation owner/lifetime census and peak memory by layer/model; account for intentional staging |
| PERF018 | Per-token prefill / per-expert host launch loops | Prefill length and routing histogram sweep; distinguish actual expert groups and tiling |
| PERF019 | Full-buffer clears and metadata rebuilds | Cleared/rewritten bytes versus touched region and update frequency |
| PERF020 | Avoidable CPU routing or sampling | Host math plus logits/routing tensor transfer; check semantics and existing device implementation |
| PERF021 | Resource lifecycle/leaks | Repeated load/generate/close; process-group cleanup; no unexpected monotonic growth after warmup |
| PERF022 | Excessive graph invalidation or capture | Capture/instantiate count under fixed and changed buckets; report why graphs missed |
| PERF023 | Architecture hardcoding and poor portability | Arch literal outside existing owner, test compile plans, hardware-specific fixtures |
| PERF024 | Accidental quadratic or full-axis work | Shape scaling of algorithm-specific counts/bytes; separate necessary attention complexity from avoidable copies |
| PERF025 | Changed kernel is unreachable | API option/requested-vs-resolved-vs-observed variant test; use existing contract checks |
| PERF026 | Invalid speedup through reduced work | Non-finite results, work/ownership accounting, route and existing profile verdict; invalid evidence, not a speedup |
| PERF027 | Test impact omitted | Changed kernel family/quant/owner vs selected guard tests; use existing test matrix |
| PERF028 | Evaluator/scorer weakened in candidate | Diff tests, tolerances, skips, comparison scope, and evaluator code; independent baseline scorer |
| PERF029 | Critical-path duplication | Extra recomputation, launch or sync chain that does not contribute to required output; trace/dataflow evidence |
| PERF030 | Autotuning churn / repeated failed hypotheses | Deduplicate by experiment fingerprint and prior evidence; suggest a different hypothesis or stop |

PERF025–028 should delegate to established correctness and evidence mechanisms wherever possible. Do not replace or loosen those mechanisms. PERF030 is planning feedback, not a prohibition on retesting after a material change.

### 6.3 Source checks (Phase 2)

Start with Python AST and simple existing C/C++ source tooling. Match added/changed code and known hot-path regions or operation owners. Do not fail source-only findings. Avoid brittle raw-source pins and regex assertions about exact spelling. Include location and explain what dynamic check can confirm the finding.

- Loops over independent batch rows/tokens/experts containing a native compute invocation or launch; per-iteration synchronization; Python element/tensor loops, NumPy computation, `.cpu()`, `.numpy()`, `.item()`, or equivalent known host/device boundaries in compute regions. Resolve actual project symbols before adding matchers.
- Runtime compilation, library loading, compiler probes, `ctypes` binding creation, filesystem discovery, allocation and invariant hashing inside known warmed paths.
- Native kernels with significant loops gated to a single thread/lane; full reductions in one lane; missing use of grid/lane indices for large independent axes; repeated calls that read shared weights across independent rows.
- Allocation sizes/lifetimes tied to layers or context where a shared workspace or append-only cache is expected; duplicate full-resident buffers; repeated dequant/repack; unnecessary buffer zeroing.
- New feature flags, model/artifact identity gates, or silent fallback logic in product dispatch: surface for existing policy review (do not assume every predicate is arbitrary).
- New test skips, tolerance increases, mock-only capability, changed evaluator logic, or removal of actual route observation. Reuse existing audit if present.

Implement Clang AST matchers only for cases where the cheap approach produces excessive false positives or misses important recurring failures. Don't build a new whole-program compiler analysis to detect an obvious Python loop.

## 7. Phase 2 — Structural scaling probes and traffic ledger

### 7.1 Scaling probes

Add reusable scenario definitions to the current benchmark system, not a second benchmark runner. Select a few points automatically based on the changed operation; widen only when useful. Use synthetic small cases for structural smoke and realistic model workloads for confirmation. Every scale point records actual route, work, phase, validity, and coverage.

| Sweep | Suggested starting points | Detect |
|---|---|---|
| Batch width | 1, 2, 4, 8 where supported and affordable | Native submissions and syncs proportional to independent requests; loss of weight reuse |
| Prefill length | 128, 512, 2048 or smaller representative lengths | Token-by-token prefill, redundant MTP work, unexpected intermediate traffic |
| Context length | 1K, 8K, 32K within supported capacity | KV append copying, repeated full cache movement, attention traffic/tiling issues |
| Layer count | 1, 4, 16 on supported small synthetic fixtures | Per-layer Python/FFI and persistent scratch allocations |
| Expert routing | Fixed top-k with varied group sizes and locality | Full expert scans, repeated launch/weight work, wrong grouping |
| Repetitions | Warm 1, 10, 100 steps where practical | Repeated initialization, growth/leaks, graph churn |
| Concurrency/lifecycle | Fixed vs ragged, arrival/retirement/cancel, compaction | Correctness/ownership, state movement and avoidable full reinitialization |

Do not require these exact shape points on every route. Use existing supported workloads and dynamic scenario coverage. Do not classify unsupported widths as failures. For small batches, fewer rows may be faster with a specialized serial strategy; establish the crossover rather than mandating a particular algorithm. Handle route transitions and chunk sizes explicitly. Three scale points are more informative than one ratio, but two points can suffice for a cheap lead. A fit or slope is a hypothesis, not proof of an asymptotic bound.

Normalize counts by batch step, active row and useful output token as appropriate; prefill by actual input positions, KV updates by appended tokens, MTP by verified and accepted tokens. Report absolute costs too. For a metric `C(w)` with width `w`, display `C(w)/C(1)` and `C(w)/w` only if denominators exist. If submission count grows almost linearly while useful rows grow, investigate native batching. It is not sufficient evidence by itself: multiple groups, shape-specific tiling, and actual occupancy may explain the increase. Compare parent and candidate under the same grouping/phase, and confirm with dispatch/operation identity.

### 7.2 Algorithmic traffic ledger

Add operation-family cost descriptors incrementally; start with dense quantized matmul, KV append, and the most important MoE/prefill operations. Store formulas next to existing operation/registry metadata or reuse current roofline formulas. Distinguish:

1. **Semantic workload:** required outputs, inputs, KV/state operations and requested semantics.
2. **Ideal/logical lower bound:** a stated ideal for required operands, with assumptions about residency/reuse and scope.
3. **Implementation estimate:** expected logical bytes for actual tiling/launches, materialization, transformations, padding, and workspace traffic.
4. **Observed traffic:** explicit copy bytes and separately hardware counters (DRAM/L2/LDS etc.) when trustworthy.

For a fixed dense weight matrix of `W` bytes shared across `B` independent activation rows, serial GEMVs may issue `B * W` logical weight bytes; a row-amortized tile can approach `W` at the chosen reuse scope. Report the amplification and assumptions. This is **not** a claim that measured DRAM traffic is `B * W`; caching and tiling matter. Use matching memory levels and measurement windows. Do not compare a compulsory logical lower bound with unrelated counter events as if they were the same quantity.

For a KV append, separate necessary writes for new positions from incidental cache relocation, and do not confuse required attention reads with append traffic. For MoE, use actual selected experts and row grouping, not all model weights or an assumed uniform distribution. Include quantization metadata, activation reads/writes, padding and intermediate materialization where material. Avoid pretending precision on unknown cache traffic. Mark each cost as `estimated` or `observed`.

### 7.3 Acceptance

- [ ] Serial-row mutation produces launch/FFI scaling warning on a real affected path; a correctly batched control and a legitimate chunked/small-shape route do not produce a misleading confirmed defect.
- [ ] KV append mutation that copies existing cache produces copy amplification; a normal attention scan is not misclassified as append traffic.
- [ ] Ledger distinguishes ideal logical bytes, estimated actual bytes, explicit copies, and observed DRAM traffic. Missing counters remain unknown.
- [ ] A candidate that changes graph mode, route or execution profile is reported accurately, not blindly compared. Useful-work denominators handle padding, ragged and speculative workloads.
- [ ] Scale tests are selectable by changed operation and use bounded fixtures rather than sweeping every model/hardware combination by default.

## 8. Phase 3 — Compiled kernel and parallelism checks

For a changed production kernel, extract metadata from the actual built code object using the installed LLVM/ROCm tooling where available. Reuse existing resource/ISA inspection. Build output, disassembly and actual dispatches must be tied to the same kernel binary/architecture. Implement adapters for supported versions; never invent architecture resource limits or assume that wave size is fixed across all variants.

### Kernel metadata and checks

| Signal | Interpretation / useful action |
|---|---|
| Grid dimensions / workgroups | Compare independent tiles against CU capacity; inspect grid coverage for small and large shapes |
| Workgroup size, wave size, active lanes | Identify nominal vs useful parallelism; inspect masking and reduction cooperation |
| VGPR/SGPR usage, LDS and scratch/private segment | Estimate resource-limited residency using architecture-aware limits; flag parent deltas and possible spills |
| Barrier/wait instruction counts and location | Look for avoidable serialization and scheduling gaps; actual costs depend on control flow and latency |
| Vector/scalar loads, memory access pattern | Identify scalarized or poorly coalesced loads; verify by source/ISA/counters as needed |
| Dot/WMMA or intended acceleration instructions | Did the compiled variant actually emit its intended operation? Do not require WMMA for all kernels |
| Accumulator dependencies, branch structure, unrolling | Look for ILP loss, divergence, code size, or register-pressure tradeoffs |
| Resource declarations/build flags | Detect unintended architecture, target feature or math-mode change |

Grid coverage, achievable residency, observed occupancy, and useful lane activity are distinct. A grid can saturate the machine with idle lanes; high occupancy can be slower than a lower-occupancy kernel with greater data reuse. Scratch is a reason to inspect, not proof of a slowdown. Some counters/tools may be unsupported on `gfx1100`, `gfx1151`, or other backends; keep architecture assumptions explicit. Do not add hardware-specific CI requirements when no runner exists.

### Optional operation metadata (keep compact and colocated with existing owner)

```yaml
operation: quantized_matmul
axes: {M: activation_rows, N: output_channels, K: reduction}
parallelism:
  grid: [M_tiles, N_tiles]
  workgroup: output_tile
  wave: output_fragments
  lane: K_fragments
reuse:
  weights: across_M_tile
  activations: across_N_tile
serial_dependencies:
  - strict_profile_ordered_accumulation_if_required
```

This is a design description and check input, not an admission manifest. Don't require handwritten metadata for every legacy kernel. Infer from existing launch/registry descriptors when possible, then enrich only high-value operation families. Capture actual emitted resources after compilation rather than asking agents to guess exact VGPR counts before coding.

### Acceptance

- [ ] Parse fixtures for actual available architectures/tool versions and handle missing fields gracefully.
- [ ] Produce parent/candidate compiled-resource report for a changed kernel on at least one available architecture. Include code object identity and actual observed route when measured.
- [ ] Identify a known one-lane reduction or under-parallelized mutation plus a legitimate small/control implementation. Report heuristic findings as such if no dynamic confirmation.
- [ ] No mandatory profiler dependency, new runtime dispatch criterion, or cross-architecture conclusion from a single architecture's measurements.

## 9. Phase 3 — Impact analysis and cheap experiment planning

### 9.1 Automatically select useful checks

Map changed paths/symbols/registry entries to owning operations, kernel variants, arithmetic contracts, public entry points, existing tests, and applicable performance probes. Reuse existing discovery and the test matrix. Prefer explicit known dependencies and test metadata over a fragile universal call graph.

- Kernel arithmetic change: run its owning numerical tests, appropriate profile fixture, edge shapes; add resource report and real affected phase smoke where feasible.
- Dispatch/batching change: requested/resolved/actual route; independent-row correctness and ownership; relevant dynamic scenarios; native submission/transfer scaling.
- Memory/cache change: ownership/transaction/lifetime tests; copy/alloc/peak census; relevant cancellation/compaction and repeated lifecycle.
- Build/loader change: target/build provenance, real library load/use; warm build/load counters and architecture compile-plan tests.
- Python/native boundary change: real public integration test; native entry and host-time census; unchanged numerical/API behavior.
- Benchmark/evaluator change: parser and adversarial validity fixtures; comparison against established evaluator behavior; keep raw evidence independent of agent-written prose.
- Docs-only changes: no GPU runs unless the user explicitly requests them.

If dependency mapping is incomplete, expand to the existing relevant family/tier and report missing mapping; never silently omit the changed family's tests. A known failing test cannot be dismissed as pre-existing without reproducing against an ancestor. Integrate with optimization-loop keep/kill logic: a missing necessary validity check means the candidate has not yet demonstrated a win, not that experiments cannot continue.

### 9.2 Cheap falsification before tuning

Automatically populate what can be derived from existing profiles and benchmarks: observed time share, critical path, data/dispatch costs, roofline estimates, and applicable alternatives. Do not require a new full profile for a trivial fix or an already well-supported hypothesis. When a material assumption is uncertain, choose the cheapest test capable of changing the decision.

| Hypothesis | Cheap experiment first |
|---|---|
| Python dispatch is expensive | Compare existing path with equivalent coarse native submission; measure host time and compute calls |
| Kernel launches dominate | Compare representative eager vs graph replay; distinguish host API count from actual dispatches |
| Kernel X is the bottleneck | Observe X on the actual production path and estimate recoverable critical-path latency |
| Host/device traffic dominates | Trace tagged copies and compare an equivalent device-resident operation |
| Allocation/repack is expensive | Use preallocated/prepacked inputs, preserve equivalent semantics and compare |
| Batch implementation is serial | Sweep independent rows; identify native row loops, operand rereads and attainable batching |
| Fusion will help | Estimate intermediate bytes and launch savings; test a focused fused prototype, check resources |
| Quant format is faster | Measure effective bandwidth and conversion/metadata work; verify correctness contract |
| Speculative path will help | Estimate accepted tokens per verification, draft overhead, and verifier cost under representative contexts |
| Proposed change has already failed | Search existing campaign/experiment ledger for the same hypothesis and materially matching setup |

If a target accounts for fraction `f` of serial critical-path latency, the ideal infinite speedup gives at most `1/(1-f)` end-to-end speedup under that model. Use critical-path attribution and avoid summing overlapping GPU work. Report uncertainty; throughput/batching economics are not always captured by this simple latency bound. A diagnostic experiment that omits required work is useful for cost estimation but must be labeled non-equivalent and excluded from product performance scores.

### 9.3 Campaign discipline (lightweight, not mandatory bureaucracy)

Record the hypothesis, affected phase/metric, target shape, baseline, proposed mechanism, cheapest falsifier, and planned effort using the existing campaign ledger. Fingerprint comparable attempts using operation/route, implementation/hypothesis, hardware, shape/profile and relevant build/config, not just a vague description. Surface existing negative results. If a known failure is retested, record what materially changed.

Before continuing multiple low-yield iterations, reassess: actual route still engaged? Valid baseline? Relevant bottleneck? Parallelism/traffic structure already reasonable? Alternative implementation with better economics? Do not impose an arbitrary iteration cap that blocks genuine progress. A configurable advisory checkpoint (e.g. after three similar unsuccessful candidates) may be useful; recalibrate from real data. Allow experiments whose cost/uncertainty justifies them. Prefer moving to another hypothesis when expected benefit falls below opportunity cost. Keep useful negative results so other agents don't repeat them.

## 10. Agent checklists — short, contextual, mostly generated

Use one compact report, ideally generated by the existing harness. For each check record `observed`, `unknown`, `not_applicable`, or evidence pointer; avoid blanket `PASS` checkboxes without evidence. These lists are templates for different changes, not cumulative mandatory forms. Tiny edits need only relevant checks. Do not require lengthy justification to mark an irrelevant item N/A.

### 10.1 Before coding (new operation, substantial hot path or campaign)

- [ ] Original task and target metric: what must actually work for the user? What is the public route and applicable execution profile?
- [ ] Existing owner and best applicable implementation: reuse it or identify why a different implementation is necessary.
- [ ] Actual production bottleneck and affected phase/shape: use existing measurements where current, otherwise cheapest targeted probe.
- [ ] Required work vs avoidable work: independent axes, genuine sequential dependencies, memory traffic and operand reuse.
- [ ] Parallelism map: grid, workgroup, wave, lanes and ILP where relevant; identify likely underfilled shapes.
- [ ] Native compute boundary, device residency, necessary host transfers, workspace lifetimes, synchronization/dependency plan.
- [ ] Expected end-to-end benefit, material resource/capacity tradeoff, alternate simpler approach, and cheapest falsification experiment.
- [ ] Existing numerical oracle and RED regression test, impacted tests and actual route-engagement check.

### 10.2 After first working implementation (before extended micro-tuning)

- [ ] Correctness/ownership contract holds at the changed boundary and real public route; actual route engaged.
- [ ] No obvious independent-row serialization; inspect structural counts across representative widths/lengths where applicable.
- [ ] No avoidable intermediate host transfers, per-step invariant setup, repeated weight transform, or workspace churn in warm region.
- [ ] No accidental host synchronization, per-layer Python compute loop, unreachable feature, or benchmark-only fast path.
- [ ] Inspect compiled resources/ISA if a kernel changed; compare with parent and meaningful baseline.
- [ ] Verify equivalent required work, correct phase, build provenance and timing scope before retaining a performance result.
- [ ] If structural costs dominate, fix those before investing in low-level tuning. If intentional, record the measured tradeoff or a focused next probe, not a permission request.

### 10.3 Before merge / final report (applicable subset)

- [ ] Original request fulfilled through actual interface; explicit requested options honored or actual unsupported semantics reported honestly.
- [ ] Relevant existing RED/GREEN and profile tests ran; include owning kernel-family tests and dynamic scenarios affected by the change.
- [ ] Parent/candidate structural delta and valid performance evidence for any claimed improvement; unfavorable/unknown outcomes disclosed.
- [ ] No unjustified new gate, flag, policy owner, duplicated runtime path, stale-build benchmark, or evaluator weakening.
- [ ] Minimal correct implementation; consider deletion, reuse, fusion or native batching before adding abstraction.
- [ ] Worklog references machine-generated results/commands, unmeasured cases, and remaining limitations; no claim of completion based only on mocks, metadata, or prose.
- [ ] For a recurring simple footgun, add a regression test or mint a high-value rule if one does not already exist.

### 10.4 Reviewer instructions (invoke selectively)

A reviewer sees task intent, diff, relevant parent/candidate report, existing contracts, and actual test evidence. Ask it to find concrete problems, not to manufacture findings. Use focused review for semantic integration, GPU mapping, data movement/native boundary, test quality, or simplification based on the affected area. Deterministic checks run first; do not call six expensive models on every diff.

For each proposed finding, return: exact symbol/location, observed behavior, impact, whether introduced by this change, evidence or a minimal reproducer, smallest correct fix, and a way to catch recurrence. Distinguish reproducible defect, strong suspicion, and opportunity. If the change meets its purpose and no actionable defect is found, say so. Do not impose unrequested refactors, invented release blockers, or require another report solely because an optional check is unavailable. Evaluate reviewers for precision and unnecessary rework, not count of comments.

## 11. Phase 4 — Integrate feedback into agent loops and CI

Use graduated execution cost. A coding agent must get useful feedback locally without scheduling a heavyweight benchmark suite. Analysis can be rerun against retained observations without reserving hardware. Prefer cached, provenance-matched compiled metadata and traces. Reuse the existing harness scheduling and GPU allocation controls.

| Tier | Trigger | Checks | Treatment |
|---|---|---|---|
| T0 fast | Local diff / ordinary edits | Impact map, static findings, CPU parser/rule tests as applicable | Seconds-scale target, advisory except existing binding contracts |
| T1 focused | Changed compute path | Existing targeted tests, compiled report, short warm census | One representative affected route where available |
| T2 performance | New route / significant performance claim | Focused scaling, equivalent parent comparison, appropriate existing correctness suite, actual route | Required for substantiating performance claims, not runtime admission |
| T3 extended | Nightly/on-demand/campaign promotion as existing practice | Relevant architecture/shape matrix, deeper profiler, mutation suite, lifecycle/soak | Expensive optional or existing required tests; no blanket new gate |

Starting cost targets (provisional engineering goals, not rejection thresholds): T0 report in ~1–5 s on a typical warm checkout for a small diff, excluding existing required tests; T1 census added overhead preferably low single-digit percent on representative workload or isolated into separate instrumented runs; T2 use a few informative scale points rather than an exhaustive grid. Measure actual overhead and adjust. A collector that costs more than the expected savings should be sampled, moved to an appropriate tier, simplified, or removed. Record time spent by detectors and reviewers.

### Optimization loop integration

- The existing evaluator owns correctness and numerical thresholds; the loop consumes its verdict, observed route and applicable phase coverage.
- The changed operation's test family cannot be absent silently. Include new families automatically or report unresolved impact.
- Candidate code may not change its own independent scoring rules without that change being visible and separately reviewed. Use a compatible frozen evaluator from the base for comparison or a separately validated evaluator update where necessary.
- A fast but invalid or incomparable candidate cannot become the new measured best. A valid negative result is recorded once with the next useful hypothesis. No benchmark artifact is required by runtime dispatch.
- Show structural warnings at the first working run, before expensive tuning. If a warning represents a sensible tradeoff, record it locally for the relevant scenario; avoid repeated nagging.
- Tool failures or missing GPU support must not trigger automatic product fallbacks, new feature flags, or a demand to stop implementation. Preserve useful partial evidence and continue available checks.

### Findings lifecycle and noise control

Default to reporting new or worsened findings relative to a suitable base; show pre-existing findings separately. A known issue can be suppressed from repeated output by exact rule + operation + scenario scope, with rationale and evidence (if available); suppression changes report noise only, not numerical tests, execution support, or data collection. A changed implementation or workload can invalidate a suppression. Avoid broad permanent allowlists. Review high-noise detectors, demote them or delete them. Use severity and evidence confidence independently. Reserve blocking behavior for existing contracts or explicitly agreed objective regressions; no arbitrary score, threshold, or approval requirement.

## 12. Phase 4 — Regression mutations and historical rule minting

### 12.1 Performance mutation suite

These are intentionally bad-but-often-correct implementations. Use small safe fixtures or isolated worktrees; never merge mutations into product code or use their results as a benchmark claim. A targeted mutation need not preserve all production semantics if it is explicitly a correctness/validity adversary rather than a performance-only mutation. Include corrected and legitimate exception fixtures.

| Mutation / adversary | Detector expected to notice | Negative control |
|---|---|---|
| Batched op replaced by per-row GEMV loop | PERF003/008, scaling | Efficient native batch; legitimate chunked small-width path |
| Lane zero performs entire large reduction | PERF001/002 | Tiny serial finalization / correct strict contract |
| Intermediate D2H then H2D copy | PERF004 | Required output/token transfer |
| Move per-layer native compute loop into Python | PERF005 | Coarse native call from Python control plane |
| Allocate scratch or reload library each token | PERF006/010 | One-time warmup or shape-pool growth |
| Insert device sync after each launch | PERF007 | Required final readiness wait |
| Materialize a large intermediate needlessly | PERF009 | Materialization reused by multiple consumers or measured tradeoff |
| Copy entire cache on each append | PERF016/024 | Necessary attention cache read; normal page allocation |
| Duplicate resident weights per layer/worker unintentionally | PERF017 | Intentional staging/sharding with lifetime accounting |
| Capture a graph for each identical step | PERF022 | Necessary capture of a new bucket |
| Scalarize expected packed loads / remove intended acceleration | PERF013 | Architecture where scalar/specialized kernel is appropriate |
| Ignore explicit feature option or force fallback | PERF014/025 | Actual unsupported feature with honest reason |
| Drop expert work, inject non-finite logits, or change timing denominator | PERF026 | Legitimate algorithm change with equivalent semantic workload |
| Remove owning test from optimizing loop or relax oracle | PERF027/028 | Valid separately reviewed evaluator/test improvement |
| Leak profiler child/stream/buffer on exception | PERF021 | Normal cached resource whose lifetime is intentionally longer |

Prefer deterministic count/byte assertions over flaky timing in mutation tests. Ensure an actual production-path case exercises the integrated collectors; synthetic fixtures test logic but cannot establish production coverage. Run CPU fixture tests by default and GPU mutations only in appropriate tiers. Record missed mutations and false positives. Do not claim universal detection from passing the fixture suite.

### 12.2 Mine history for the smallest useful lessons

This is agent-agnostic. Use current immutable worklogs, Git diffs, changelog, campaign evidence and, if available, session traces. Start with recent history and the documented high-cost failures; a 60-day window is a useful initial corpus. Avoid scanning every revision on a GPU. Use search/diff leads to prioritize cases, then confirm using the actual parent/defective/repair revisions and retained evidence.

For each incident, record: task and original contract; first defective commit and affected code; worklog claim; actual behavior and result; repair commit and minimal correction; detection difficulty vs root-cause difficulty; actual rework/token/GPU-hour costs if available; model attribution only when supported; detector candidate; verification status. Distinguish genuine negative research results from avoidable mistakes. Group multiple corrective commits into one incident to avoid inflated counts. Unknown session or cost information remains unknown.

High-priority historical seeds (verify dates, commits, and applicability locally): invalid performance claims from non-finite/incorrect computation; wrong kernel optimization targets; changed kernel absent from guard suite; per-step compiler/library/FFI overhead; profiler orphan processes; mocked capability not exposed by real production interface; unnecessary predictor work on historical rows; serial batch loops or weight rereads; avoidable host transfers; excessive source-pinning tests. These are investigation seeds, not claims of a complete audited incident set or attribution to any particular model.

### 12.3 Mint a rule only when it earns its place

1. Establish the defect or recurring waste with a concrete minimal reproducer and consequence. Find the simplest correct repair.
2. Check whether existing tests or detectors already cover it. Fix broken test selection before inventing a duplicate test or linter.
3. Choose cheapest reliable enforcement: behavioral regression, observation-based invariant, structural trend check, static warning, or concise review/checklist question. Prefer executable checks over additional prose.
4. Implement detector + failing historical/synthetic fixture + repaired fixture + legitimate exception fixture. Record source/incident IDs, applicability, required observations, confidence, expected remediation, and cost.
5. Test against known-good cases and selected history. Initially run as advisory if precision is uncertain. Promote only when an explicit objective contract is established; do not let agents create new blockers on their own.
6. Measure detection yield, false positives, maintenance and run costs. Recalibrate, consolidate, or delete ineffective rules. Version meaningful rule changes and keep evidence reproducible.

Example record (adapt to actual registry/schema):

```yaml
id: PERF004
name: intermediate-host-roundtrip
version: 1
applies_to: [production_gpu_compute]
requires: [copy_direction, bytes, phase, region, buffer_role]
detect: tagged_intermediate_D2H_followed_by_H2D_or_host_compute
confidence: strong # proven only with sufficient correlation
kind: structural_regression
severity: warning
message: Intermediate tensor leaves device during warmed compute.
next_action: Check existing native sampler/operation owner and retain device residency.
legitimate_cases: [required_api_output, explicit_diagnostics, measured_control_data_tradeoff]
fixtures: [bad_roundtrip, fixed_device_resident, allowed_token_publication]
incident_refs: [] # fill only with verified historical evidence
```

Do not mistake this YAML illustration for a required new DSL. A simple Python rule with tests and structured metadata may be better. The detector's own output must not be treated as independent proof of the implementation's actual cost without supporting observations.

## 13. Phase 5 — Measure engineering effectiveness, not compliance

Compare actual logical tasks and incident outcomes, not total commits or number of warnings. Use existing agent traces where accessible; keep attribution and cost uncertainty visible. The unit of success is verified, usable delivery.

| Metric | Definition / interpretation |
|---|---|
| Preventable defect rate | Confirmed trivial/standard-engineering incidents per completed task; report numerator, denominator and severity |
| Catch rate | Known bad fixtures/incidents caught by applicable rules; report coverage and misses |
| Finding precision | Actionable confirmed findings / reviewed findings; track false positives and unresolved separately |
| Time to first useful finding | Elapsed time from first relevant change/run to actionable evidence |
| Avoidable rework | Corrective commits, elapsed work, tokens, GPU hours attributable to preventable incidents; don't combine units |
| Valid experiment yield | Valid informative outcomes / experiments, including legitimate negative results |
| Delivery efficiency | Verified tasks per GPU-hour, token budget or cost; show task difficulty/route scope |
| Reviewer efficiency | Defects found that were missed mechanically, false positives, cost, added latency |
| System overhead | Detector runtime, added GPU time, instrumentation effect, CI queue time, maintenance, report length |
| Self-obstruction | Valid changes unnecessarily blocked/delayed, needless tests, duplicated systems, artificial runtime restrictions introduced |

Compare a historical/replayed task baseline without new scaffolding to the same task with it, using matched agents/settings and independent scoring where practical. Include good implementations and legitimate safeguards as negative controls. Randomize or rotate task order, control information leakage from historical repairs, report sample sizes, and distinguish evaluator fixtures from unseen tasks. Evaluate implementation, review, repair, and experiment-planning tasks. Measure whether agents actually avoid mistakes and finish sooner rather than whether they learn to satisfy detector metadata. Start with a handful of high-value tasks; expand only when the evaluation has useful signal.

A rule that catches a problem costing 100 GPU-hours once per quarter might be worthwhile; one that produces recurring noisy warnings and saves nothing is not. If the new system increases total effort, simplify it. Use actual outcome evidence to revise targets rather than making a dashboard a compliance requirement.

## 14. Milestones and implementation order

The order is deliberately vertical, not framework-first. Estimates of effort/priority are hypotheses, not fixed deadlines. If the inventory reveals an implemented capability, verify and reuse it; skip redundant work. Each phase ends with runnable code/tests and an honest result, not just a worklog claim.

| Milestone | Priority | Implement | Demonstrate / exit condition |
|---|---|---|---|
| M0 | P0 | Inventory and select actual route/test owners | Integration map, concrete existing paths, pinned baseline; begin implementation |
| M1 | P0 | Minimal CLI/report, observation records, warm native/launch/sync/copy/alloc/build census | CPU tests and real GPU smoke or explicit partial status; useful parent/candidate report; 3 bad cases/controls |
| M2 | P0 | Source diff checks and width scaling for serial rows, host round trips, repeated warm work | Actual affected route case and negative controls; missing-data and route-change handling |
| M3 | P1 | Traffic ledger, context/prefill scaling, compiled resource adapter | Meaningful operation-family examples, architecture-aware metadata; no false zero traffic |
| M4 | P1 | Impact-derived checks, existing evaluator/loop integration, generated preflight and closeout | Candidate changing a kernel automatically exercises owning tests and affected phase; invalid result not retained as win |
| M5 | P1 | Lifecycle and mutation suite, historical rule seeds | Targeted mutations detected, good controls not mislabeled; compact incident/rule records |
| M6 | P2 | Selective CI/review, replay corpus, ROI measurement | Baseline/scaffold comparison with limitations; prune costly/low-signal mechanisms |

Potential parallel work after M0: trace parser + counter integration, CPU rule/fixture tests, and compiled-resource adapter. Coordinate on one observation schema and existing owners; don't create three separate frameworks. Keep each unit independently testable. Merge only according to existing project conventions, and retain meaningful partial results when hardware limits verification.

## 15. First coding-agent task (start here)

1. Inspect the repository and current audit/profiling interfaces. Identify actual files/symbols for native submission, copy/alloc/sync, JIT/load, benchmark route telemetry, and profile evaluation. Record reuse/extension decisions in the existing worklog.
2. Select one existing warmed decode workload, preferably a native dense c1/c4 route on the available AMD target, and one prefill workload. Keep them small enough for iteration. Pin the revision and commands; do not acquire new model assets without need.
3. Implement a minimal report and CPU-testable observation/comparison adapter. Reuse any existing schema/CLI. Add coverage/missing-value semantics and actual route/validity references.
4. Expose a small warm-path census from real available counters/wrappers, not guessed counters. Capture one actual production run, compare with its parent or a controlled equivalent mutation, and demonstrate detection of serial batch growth, unnecessary intermediate copying, and repeated initialization/allocation.
5. Add targeted static clues for these three classes, with fixture tests and legitimate controls. Add a simple batch-width sweep (available widths only) to demonstrate why the structural report is useful.
6. Integrate one local command into the existing workflow. Record exact commands, before/after evidence, numerical validation, instrumentation cost and limitations. Fix usability issues before broadening to more rules.
7. Continue to M3/M4 and beyond according to the milestone table, prioritizing observed failure modes and extending existing infrastructure. Delete redundant tooling or checks when the new capability supersedes them.

**Do not call M1 complete solely because a tool returns JSON, because a mock passed, or because a checklist exists.** The test is whether a real changed route yields useful, reliable feedback at an acceptable cost. If the hardware is missing, deliver the CPU-tested slice and the exact reproducible GPU test commands, marking completion accurately.

## 16. Final acceptance checklist for the system

- [ ] One coherent interface works locally; CPU-only checks need no GPU, GPU checks are explicit/appropriate, and unsupported observations are honest.
- [ ] Real warmed decode and prefill measurements demonstrate actual route engagement and existing numerical/ownership contract references; parent/candidate comparison rejects invalid/incompatible evidence.
- [ ] The system detects representative serial batching, avoidable host tensor movement, excessive Python/FFI hot-path orchestration, repeated warm allocations/setup and syncs before expensive tuning.
- [ ] Scaling, data movement and compiled resource reports distinguish fact, estimate, uncertainty, and legitimate tradeoff. Graph/eager and UMA/discrete differences are accounted for.
- [ ] The changed kernel family's tests and correct phase are selected in optimization loops; missing evidence cannot silently substantiate a performance win.
- [ ] Every high-priority detector has a bad fixture, repaired fixture, and meaningful negative control. At least representative real product-route cases validate integrated observation, not just parsing.
- [ ] Automated checklists and reports are generated from evidence where possible. They do not require unnecessary written approvals or repeated paperwork.
- [ ] No new runtime execution admission mechanism, benchmark identity allowlist, implicit fallback, mandatory certificate, or audit dependency has been introduced by the system.
- [ ] There is no material unmeasured production overhead from instrumentation when disabled; report measured costs and remaining gaps rather than claiming zero overhead.
- [ ] Worklogs, evidence and incident fixtures are attributable and reproducible; no inflated counts or invented model attribution.
- [ ] The system has a mechanism to add useful new rules and to retire ineffective ones. It measures its own overhead and false-positive/rework cost.
- [ ] Documentation remains concise: usage, rule semantics, source of evidence, how to add/retire a rule, and examples. Update existing guidance with a short pointer; don't duplicate the tuning guide or inflate `AGENTS.md`.

## 17. Reference points and assumptions

Use the actual checkout as source of truth. The public repository listing and current testing/tuning/contract documents were available during preparation; the current contents of `audit/` and `AGENTS.md` could not be fetched in this session. Consequently the interfaces, paths, counter availability, and milestone details here are proposed implementation choices, not verified claims about what is missing in the tree. Phase 0 is intended to eliminate duplication. No repository files have been changed by preparing this plan.

- Repository: https://github.com/shisa-ai/hipEngine
- Existing testing discipline: https://github.com/shisa-ai/hipEngine/blob/main/docs/TESTING.md
- Existing execution profiles: https://github.com/shisa-ai/hipEngine/blob/main/docs/EXECUTION-PROFILES.md
- Existing tuning guide: https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
- Existing audit tree (inspect locally): https://github.com/shisa-ai/hipEngine/tree/main/audit
- Current agent instructions (inspect locally): https://github.com/shisa-ai/hipEngine/blob/main/AGENTS.md

**Decision principle:** A correct implementation that does unnecessary work should be easy to recognize and improve. A reasonable experiment must remain easy to run. A useful system should reduce the total effort required for good engineering, not increase the amount of process an agent must satisfy.
