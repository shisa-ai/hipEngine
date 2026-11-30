# Performance analysis

`python3 audit/audit.py perflint --help` is the advisory interface. It does
not refresh debt inventories or change product dispatch. Only explicit `capture`
and `check` invocations execute workloads; `check` defaults to the unit tier.
Exit status is `0` for completed analysis
(including findings or unavailable collectors), `2` for malformed analysis input.
A failed workload retains its ordinary exception/nonzero exit; it is not a pass.

```bash
python3 audit/audit.py perflint preflight --base HEAD
python3 audit/audit.py perflint preflight --path hipengine/runtime/gguf_linear.py
.venv/bin/python audit/audit.py perflint check --path audit/hipaudit/perflint/impact.py \
  --tier unit --results-dir /tmp/perflint-checks
python3 audit/audit.py perflint diff --base HEAD
python3 audit/audit.py perflint diff --base main --merge-base --staged --format json
python3 audit/audit.py perflint trace --input /tmp/profile --marker perflint.decode
python3 audit/audit.py perflint report --capture /tmp/capture.json \
  --trace-dir /tmp/profile --phase decode --output /tmp/decode.json
python3 audit/audit.py perflint evaluate --packet /tmp/profile-inputs.json --scorer-base HEAD
python3 audit/audit.py perflint closeout --run /tmp/decode.json \
  --packet /tmp/profile-inputs.json --impact /tmp/preflight.json
python3 audit/audit.py perflint compare --base /tmp/parent.json --candidate /tmp/candidate.json
python3 audit/audit.py perflint scaling --input /tmp/c1.json /tmp/c2.json /tmp/c4.json \
  --metric hip.kernel_launch_api_calls
python3 audit/audit.py perflint kernels --arch gfx1151 --input /tmp/candidate.so \
  --base /tmp/parent.so --objdump "$ROCM_PATH/lib/llvm/bin/llvm-objdump" \
  --output /tmp/resources.json
python3 audit/audit.py perflint traffic --input /tmp/operation.json --output /tmp/traffic.json
python3 audit/audit.py perflint explain PERF004 --format json
```

`diff` compares the selected revision with the worktree (including untracked
source) or, with `--staged`, the index. It reports new findings, with pre-existing
and resolved findings in separate JSON sections. Python compute-owner AST checks
resolve imported launch, copy, allocation and setup calls in warmed owners.
Native HIP/CUDA checks tokenize explicit `__global__`
kernels and flag lane-zero reductions or long index-free loops. These are
heuristics: macro expansion, indirect calls, launch geometry, dependencies and
arithmetic contracts are not resolved. Literal loops of at most 32 iterations
are omitted as a noise control, not a hardware limit. Dynamic loop extents remain
unknown; tiny runtime loops and strict ordered reductions may be legitimate.
Parse errors are unknown coverage, not clean results.
PERF010 flags known GGUF weight repackers inside compute loops as source clues;
it does not infer invariant inputs. Its observation rule requires repeated
`packing.executions` with role `invariant` and a shared generation identity in
`correlation`. The public capture does not collect that metric automatically.
PERF011 compares same-module, undecorated top-level compute-named functions with
identical signatures and bodies of at least three statements. It excludes
reference/preparation names and trivial wrappers. Names can include control
helpers, so a match is a source-reuse lead, not proof of duplicated GPU work or
semantic equivalence. Cross-module implementations and registry resolution are
outside this check.
PERF020 recognizes straight-line `copy_device_to_host(host_array_ptr(host), ...)`
followed by NumPy `argmax`, `argsort`, or `argpartition` on the same named host
array in a compute owner. The copy writes into the array; its return value is not
a tensor. Rebinding the array breaks this association. Aliases, indirect calls,
array mutation and branch-dependent dataflow are not resolved. A match is a
source clue; buffer size, avoidability and equivalent device semantics still
need runtime inspection. CPU-reference owners and unrelated host metadata
selection are controls, not findings.
PERF023 flags literal architecture comparisons in the Python dispatch, model,
generation and runtime owners. Backend kernel files, tests and standalone help
strings are excluded. Capability errors and guards for recorded failures can
legitimately match: this is an ownership-review lead, not proof that a guard
should be removed. Indirect comparisons and compile-plan correctness are outside
this lexical check.

Analysis commands support `--format text|json` and `--output`. Counts belong to
the batch and measured owner window. Scaling normalizes by logical steps and
useful work, including actual input positions. `--axis context_length` analyzes
prefill-length or decode-context changes in retained reports. A proportional
trend is a lead, not proof of a defect. Different source, route, shape, graph
mode, profile, environment, instrumentation, or observation scope prevents
ratios. Missing/ambiguous metrics remain unknown. Parent and candidate need
separate scaling series; do not mix their implementations into one sweep.
Numerical eligibility is unknown until independently
validated evaluator evidence is attached; a census cannot certify correctness.

PERF024 examines explicitly attributed `kv.relocation_bytes` observations with
unit `bytes` across at least three compatible `context_length` points. Appended
input positions per logical step must be positive and unchanged. Every point
after the smallest context must grow faster than the context ratio raised to
1.5; this is an advisory threshold, not an asymptotic-complexity verdict.
Observations tagged `required_compaction`, `required_relocation`, or
`storage_policy_change` suppress this advisory without changing the reported
ratios. Attention-read and generic copy metrics do not trigger it. The public
collector does not currently attribute KV relocation bytes: supply an actual
operation-specific observation, or leave this coverage unknown.

## Inspect route, dependency, and experiment records

These CPU-only adapters analyze supplied records; they do not collect additional
runtime evidence or change execution eligibility.

```bash
python3 audit/audit.py perflint route --input /tmp/sampler-arm.json --label native --format json
python3 audit/audit.py perflint dataflow --input /tmp/operations.json --format json
python3 audit/audit.py perflint experiments --input /tmp/attempts.json --format json
```

`route` accepts one raw sampler-arm object from the service proof in
`scripts/gguf_p6e_cancel_refill_proof.py`, not its stored gate verdict. Use
`--label host` or `--label native` to name the requested sampler. The arm needs
`enabled: true`, a matching `route_counter` (`host_sampler_requests` or
`native_sampler_requests`), and a finite nonnegative `route_delta`. The adapter
reruns the existing sampling gate, including its status and output checks.
PERF025 reports a counter below one; output inequality alone does not trigger it.
Missing, disabled, or mismatched counter evidence remains unknown. This is a
sampler-route diagnostic, not general changed-kernel reachability or a binding
to a timing census.

`dataflow` accepts `schema_version: 1`, lists of `external_values` and
`required_values`, and a `nodes` list. Every node declares `id`, `operation`,
`parameters` (an object), `inputs`, `outputs`, `after` (dependency IDs), and
`side_effects`. Value IDs must identify immutable generations, with one producer
per value; use distinct IDs after mutation. PERF029 identifies repeated
operations with equal parameters and ordered inputs when an earlier pure
operation's outputs are unused and it precedes required output work. Both
operations must explicitly declare `side_effects: false`. Required consumers,
changed input generations, and unknown side effects prevent that finding.
Missing producers or cyclic dependencies leave analysis unknown. These supplied
contracts need source or trace validation: ordering alone establishes neither
the longest wall-time path nor that removing synchronization is safe.

`experiments` accepts a JSON list of objects containing `hypothesis` (nonempty
text) and `run` (the existing perflint run envelope). PERF030 groups distinct run
IDs by exact hypothesis, source, loaded builds, environment, collector, scenario,
work, workload identity, and variant manifest. It advises when at least two
runs in a group record invalid work or failed correctness. Duplicate receipts
do not count twice; changed identities form separate groups. Missing stable
source identity, build output hashes, workload identity, or variant manifest
leaves coverage unknown. This does not replay recorded failures or classify
valid-but-slower attempts. Intentional replication remains allowed; the advisory
never prevents a rerun.

## Review repeated census findings

`report` includes a `scope` hash on each finding. To omit a reviewed advisory
from text output, pass `--dispositions /path/to/dispositions.json`:

```json
{"schema_version":1,"entries":[{"scope":"<copy the finding scope>","disposition":"reviewed_tradeoff","reason":"Required output readiness"}]}
```

JSON retains the finding, evidence and rationale. The scope includes rule/version,
evidence, source/build, environment, scenario and workload identity; a change
leaves the disposition unmatched. `unmatched_dispositions` lists stale or
inapplicable entries. Only opportunity findings can be marked this way;
measurement-validity checks and numerical verdicts are unchanged. This applies
to census `report` output, not a global rule allowlist.

## Select tests and probes

`preflight` uses the same Git diff selection as `diff`, or explicit repeatable
`--path` arguments. Dependency mapping reads the current worktree; staged path
selection explicitly reports that limitation. It follows imports and literal
native-source references to suggest owning tests, grouped by the existing
execution tiers. Dependency chains
are included in JSON. Nothing is imported or executed for discovery; GPU probes
require a separate explicit invocation with local assets.

Python and native source traversal allow three dependency edges to reach tests
through a wrapper and caller. Missing owners, parse
failures and deeper callers are reported as unresolved, with broader-tier fallback
commands. A matching import establishes relevance, not complete test adequacy.
Dynamic registry dependencies still need review. Docs-only changes select the
existing documentation gate and no GPU work.

Pass repeatable `--selected-test` module paths from an optimization loop to expose
omitted tests as PERF027. Changed tests/evaluator inputs receive a PERF028 review
lead, not an accusation of weakened scoring. Compare with the independent base
scorer before accepting a performance claim; preflight does not certify a win.

## Execute selected tests

`check` recomputes impact from the worktree and runs selected modules through
pytest. It never executes command strings from a report. Unit tests run by
default; repeat `--tier` to explicitly select integration, GPU, or other tiers.
Use the Python environment that supplies those tests' dependencies. Each batch
has a `--timeout` (default 300 seconds) and reuses the profiler's process-group
cleanup. Results must go in a new directory outside the source repository.

`checks.json` records source fingerprints, commands, raw JUnit/log hashes and
collection outcomes. A passive pytest plugin records deselection and unfinished
collection. Skips, missing outcomes, omitted tiers and unresolved impact keep the
coverage verdict unknown. Test failures remain failures. The adapter clears
`PYTEST_ADDOPTS` and configured `addopts` to prevent hidden selection filters;
conftest and ordinary plugins still run. This is not a sandbox, signed proof, or
an independent review of candidate test adequacy.

Pass `closeout --test-results /tmp/perflint-checks/checks.json` to reopen raw
results, rederive impact, and check source identity against both the current
worktree and measured phase. Stored summaries are not accepted as verdicts.
Source edits require a new execution receipt; do not overwrite the old one.
Completed test analysis exits `0`, including failed/unknown coverage; collection
errors and timeouts exit `2`. `--fail-on-test-failure` additionally exits `1`
for raw test failures; advisory findings, skips and coverage gaps do not fail
that CI mode. Neither exit code alone certifies correctness.
Docs-only checks remain in `preflight`; `check` does not substitute pytest for
the documentation gate.

## Execute affected public phases

To run the impact-selected public workload after selected tests, supply both
`check --phase-model /path/to/model.gguf --phase-backend hip_gfx1151` in a
working ROCm environment. Without these options, `check` launches no GPU probe.
The probe reuses `capture` with c1, a 16-token prompt, four output tokens and two
measured repetitions. It is a small prefill/decode smoke, not coverage of every
impacted shape or a kernel-profiler run.

The results directory contains `phase-execution.json`, `phase-capture.json` and
phase stdout/stderr. Existing raw phase files cannot be overwritten. The receipt
records failures and hashes; command success does not establish numerical
qualification. Inspect `phase_execution` separately from the test verdict.

Build a phase report from that capture with `report`, then pass
`closeout --phase-results /tmp/perflint-checks/phase-execution.json` alongside
`--run`. Replay checks raw hashes, capture identity, source stability and work in
the requested phase. A different capture or missing phase remains unknown.
Missing kernel traces remain unknown in the phase report even when owner work
was observed. This receipt does not replace `--test-results` or profile evidence.

## Pull-request checks

`.github/workflows/perflint.yml` runs preflight and impacted unit tests for
source/test/tooling changes. It compares against the pull request merge base,
uses a CPU-only runner and preserves raw results as workflow artifacts. GPU,
integration and broader unresolved coverage remain explicit follow-up work.
Performance findings stay advisory; only test failures or tool errors fail the
job. Release validation in `publish.yml` is unchanged. This does not configure
branch-protection requirements or prove the workflow ran on GitHub.

## Replay retained c1 numerical trajectories

`scripts/execution_profile_gguf_c1_route_gate.py` saves raw strict and repeated
candidate trajectories by default in a unique directory beside its `--json`
output. The result's `raw_trajectories` field records that directory, prompt
labels, and hashes of the NPZ files containing FP32 logits and selected token IDs.
Keep those files with the JSON; copying the JSON alone does not preserve the inputs.
The directory reference is absolute; update it when moving the artifact bundle.

```bash
.venv/bin/python audit/audit.py perflint trajectory-replay \
  --input /tmp/c1-gate.json --candidate router_f32w_coop_persistent \
  --scorer-base HEAD --output /tmp/c1-replay.json
```

This CPU-only adapter checks file hashes and runs the existing numerical scorer
from the committed revision. Stored numerical verdicts are ignored. Input
adaptation and exact repeat comparison run locally, not in the frozen scorer.
Default text output shows numerical and repeat results separately. Exit `0`
means analysis completed, even if a check failed; malformed inputs exit `2`.

This is numerical-only evidence. It does not independently validate producer
identity, actual route engagement, ownership, state-repeat summaries, task
quality, or association with a timing census. It never marks a measured best.
A producer run with `--limit` remains a screening run even when replay passes.
Use the full profile interface below for its separate capture contracts.

## Replay correctness evidence and generate closeout

`evaluate` runs the existing `scripts/execution_profile_gate.py` from a committed
`--scorer-base` in an isolated temporary directory. Its local evaluator modules
come from that revision, not the candidate worktree. It reopens raw captures and
logit arrays, records input hashes, and detects inputs changed during evaluation.
It does not accept stored verdicts or threshold overrides. Nothing runs on a GPU.

The packet is JSON with `schema_version: 1`, `arithmetic_class` (`T0`–`T3`), and
paths named after the existing gate options: `variant_manifest`,
`strict_manifest`, `strict_capture`, `candidate_capture`, `expected_controls`,
`strict_expected_controls`, and `task_results`. Repeatable options are lists:
`repeat_capture`, `isolation_capture`, `batch_invariant_capture`, and
`comparison_controls`. `bf16_logits` is optional. Paths are relative to the
packet. See `docs/TESTING.md` for the gate's capture and fixture contracts.

Optional `capture_provenance` names the separate receipt emitted by
`scripts/execution_profile_gguf_control_smoke.py`. Replay checks its capture and
external logits hashes against the inputs actually scored, rejects missing or
duplicate capture references, and checks recorded source stability. Closeout
reports this as `producer_capture_association`, separately from census binding.
The receipt preserves the producer's schedule-derived control and smoke-only
coverage labels; matching hashes do not establish producer authenticity or a
complete profile contract.

`closeout` combines a phase report with optional parent, impact, and raw evaluator
inputs. It reruns the evaluator rather than trusting an earlier report.
Missing or incompatible parents produce a PERF015 advisory, not an invalid-work
verdict; a compatible parent alone does not establish the strongest baseline. Completed
analysis, including a rejected numerical candidate, exits `0`; a scorer crash or
malformed packet exits `2`. Missing raw data remains unavailable. Supplied task
verdicts and expected controls still require independent provenance review.

A matching variant manifest does not bind separate quality captures to a census's
model data, source/build, shape or actual route. With census-bound public
diagnostics, `profile_public_schedule_match` compares candidate and repeat
capture schedules one-to-one using exact request IDs, input tokens, positions
and context lengths. `evaluation_provenance_association` additionally requires
the evaluated profile/manifest and producer source, builds, model fingerprint
and entry point to match. These checks associate recorded inputs; they do not
establish complete observed controls, isolation or task quality. Full-profile
coverage remains unknown, so closeout keeps measured-best eligibility false.
Public numerical diagnostics have a narrower provenance binding, described below. Selected tests alone are not proof they ran; attach the raw
execution receipt separately. These are
limits on claims, not restrictions on running a candidate. A frozen scorer also
assumes a trusted base revision and Python environment; it is not a sandbox for
untrusted code.

## Capture public-route numerical diagnostics

Add `--census-quality-dir /tmp/quality` to an owner capture to save full
logits and observed host request/slot/KV ownership facts after public
prefill/decode steps. Multi-request capture maps packed prefill and eager packed
decode logits by observed session identity; unsupported or ambiguous mappings
remain unavailable. Capture strict and production separately, with different
output directories:

```bash
python3 audit/audit.py perflint quality --strict /tmp/strict-capture.json \
  --candidate /tmp/production-capture.json --scorer-base HEAD --output /tmp/quality.json
```

`quality` checks raw input hashes and replays the committed evaluator's numerical
smoke on aligned input-token schedules. It reports repeated-logit equality,
observed host ownership and live-state finiteness separately. Diverged
free-running schedules are not compared. Request-relative checkpoint reads
support contiguous uniform BF16 KV and FP32 recurrent state; other state formats
remain unknown. When live decode state remains in the packed owner, the adapter
does not read a potentially stale session checkpoint. Graph replay and compact
decode do not yet have dedicated multi-request logits observers. Scheduler
`physical_slot` and `resident_storage_slot` are separate coordinates; missing
prefill scheduler mappings remain unknown. This does not supply device transaction telemetry, neighbor
isolation, or the full task suite, and cannot certify the full profile contract.

Pass `quality --run /tmp/decode.json` to compare the candidate diagnostic's
source, builds, environment, manifest and workload digests with a census.
Missing identity or mismatches remain unknown. To replay this bounded evidence
in closeout, supply both `--quality-strict /tmp/strict-capture.json` and
`--quality-candidate /tmp/production-capture.json`. A matching diagnostic is
not a full profile pass. Closeout reports same-schedule repeatability and state
finiteness separately. A bound numerical, repeatability, state or ownership
failure invalidates the evidence; missing observations remain unknown. Replayed
owning-test failures invalidate a census only when source commit and dirty
fingerprint match.

Exposed device-span tensors are read with a bounded diagnostic copy. Uniform
c1 live counts are compared with host context; global page-table entries are
compared with request allocation pages. Absent fields, unsupported coordinate
systems and unavailable prefill spans remain unknown. Results are also separated
by measured phase, so missing prefill observations do not hide observed decode
checks.

During prefill, a temporary hook records scratch arguments at the
full-attention layer call. `prefill_argument_consistency` checks observed c1
chunk bounds, device row positions and live counts against the request context.
It does not establish that every layer was observed, validate all page ownership,
or replace transaction checks. The hook is restored on normal and exceptional
exit. `audit/fixtures/perflint/integrated-public-gfx1151-20261129.json` records a
real public-route validation of these diagnostics and its remaining unknowns.

Diagnostic capture also records calls to the owner's `note_execution_commit`
boundary, including return and exception outcomes. `commit_event_consistency`
checks recorded request IDs and event order. An absent hook or empty event
stream remains unknown, not a complete transaction pass. The validated
`native_c1_eager` autoregressive route does not call this boundary; its production
caller is the MTP adapter. Scheduler append and publication checks cover separate
host boundaries. `audit/fixtures/perflint/public-commit-boundaries.json` retains
a hash-linked real public-run example and its CPU-replayable observations.

These readbacks add synchronization and copies. They cannot be combined with
`--profile`, `--census-no-hooks`, or wider batches, and `report` refuses to use
them as timing evidence. Only the explicit analysis invocation installs hooks;
ordinary product inference has no audit dependency.

## Historical references and replay fixtures

`python3 audit/audit.py perflint history` verifies curated local Git source
hashes and inspected fragments without fetching, checking out or executing
historical code. Missing objects remain unavailable. This verifies source
identity, not historical GPU results, incident rates or agent attribution.

`audit/fixtures/perflint/replay.json` contains known bad, repaired and legitimate
source controls. Run the corpus through the local interface:

```bash
python3 audit/audit.py perflint replay --input audit/fixtures/perflint/replay.json \
  --output /tmp/perflint-replay.json
```

The report records the corpus hash, per-case mismatches, aggregate and `by_rule`
true positives, false positives and misses. `unresolved_cases` lists analyses
without an observed or partial result; absence of a finding there is not a
successful negative control. Rules absent from `by_rule` have no positive or
error observations in that corpus, not demonstrated effectiveness. Source is parsed, not executed. A malformed corpus exits
`2`; a completed replay exits `0` even when its report status is `failed`.
Parser errors cannot count as matching negative controls. These fixtures test
detector behavior; they do not measure agent productivity or unseen-task results.

## Capture a real route

Use the host's existing ROCm environment. No download is performed. The driver
calls `LLM.generate_detailed()` with prefix reuse off, discards one same-shape
warmup, then records independent repeated requests. Existing native owner
manifests and actual kernel traces establish route engagement. This first
adapter targets the GGUF Qwen dense/MoE owner, not every model plugin.

```bash
python3 audit/audit.py perflint capture --model /path/to/model.gguf \
  --backend hip_gfx1151 --concurrency 1 --prompt-length 32 --decode-tokens 8 \
  --compiler-version-file /tmp/hipcc-version.txt --census-repetitions 3 \
  --census-no-hooks --out /tmp/uninstrumented.json
```

Warm the exact configuration outside the profiler first. For tracing, use
`hipengine.benchmark.roctx_discovery.prepare_override` to resolve the installed
SDK ROCTx library, and put its override and dependency directories on
`LD_LIBRARY_PATH`. Verify `rocprofv3 --help` before selecting trace domains:

```bash
rocprofv3 --kernel-trace --marker-trace --hip-runtime-trace \
  --memory-copy-trace --memory-allocation-trace --output-format csv \
  -d /tmp/profile -- python3 audit/audit.py perflint capture \
  --model /path/to/model.gguf --backend hip_gfx1151 --concurrency 1 \
  --prompt-length 32 --decode-tokens 8 --compiler-version-file /tmp/hipcc-version.txt \
  --cache-root ~/.cache/hipengine/build --require-cached-build --profile \
  --out /tmp/capture.json
```

The scoped trace adds no synchronization inside owner calls. Host ranges are
joined to asynchronous device activity by process/correlation ID, not guessed
idle gaps. Raw traces stay outside Git. Reanalyze them without GPU work.
`hipengine.benchmark.rocprof_cache` provides cache-only checks and bounded
process-group cleanup for automated campaigns.

## Inspect target engagement

Use an exact kernel symbol from trace JSON to inspect its correlated activity:

```bash
python3 audit/audit.py perflint trace --input /tmp/profile \
  --marker perflint.decode --target-kernel '<exact kernel symbol>'
```

Each kernel row includes `summed_duration_ns`. Overlapping dispatch durations
count repeatedly: this is device activity, not elapsed time or critical-path
cost. `target_activity.activity_share` uses the sum of correlated kernel activity
as its denominator, not host time or the request duration. It excludes
uncorrelated activity and cannot predict end-to-end speedup.

An absent target in a nonempty correlated trace raises PERF012 as a route-review
lead. Empty traces and missing timing remain unknown. Check symbol spelling,
phase and trace coverage before concluding that a requested implementation did
not run. Host-side optimization targets require separate host profiling.

## Observe resource lifetimes

Use `capture --census-lifecycle-cycles 3` to repeat the same public workload's
create/use/close sequence in one process. It cannot be combined with trace or
quality capture. Analyze the resulting file with
`perflint lifecycle --input /tmp/lifecycle.json`. Only the explicit capture
uses the GPU; report replay is CPU-only.

The report compares live tracked bytes and allocation counts after close, not
cumulative allocation traffic or peak capacity. Repeated growth raises PERF021;
a one-time cache plateau does not. Missing snapshots or incompatible cycles
remain unknown. Memory coverage is the existing `hipengine.core.memory`
allocation and committed VMM accounting. Explicit lifecycle capture also counts
successful `HipRuntime` stream/event create and destroy calls across threads.
These scoped hooks are restored on exit; ordinary inference does not install
them. Repeated growth in observed live handles raises PERF021; a cache plateau
does not. Missing snapshots or unmatched destruction leave handle balance unknown.
Zero calls means none passed through these methods, not that the driver owns no
resources. Driver caches, library-internal resources and child-process inventories
are not inferred from these counters.

## Inspect compiled kernels

`kernels` reads existing HIP libraries, classic clang bundles, or AMDGPU ELF
code objects. It never compiles, loads a library, or reserves a GPU. `--base`
compares matching kernel symbols; missing fields and changed architecture/wave
modes do not produce definitive deltas. `--objdump` optionally adds static
instruction counts from the installed LLVM tool. Tool failure preserves the
metadata report and names unavailable ISA coverage.

The register ceiling reuses `scripts/gguf_prefill_kernel_resources.py` only for
its supported architecture and wave mode. It is not observed occupancy or useful
lane activity. Scratch growth is a reason to inspect, not proof of a slowdown.
Use `--capture /tmp/capture.json --run /tmp/decode.json` to bind the candidate
hash to retained loaded builds and phase kernel symbols. The trace lacks
code-object addresses, so this join cannot exclude symbol collisions. Other
backends and newer bundle formats need adapters; none are product restrictions.

## Estimate operation traffic

`traffic` accepts a JSON descriptor for `dense_matmul`, `selected_experts`,
`kv_append`, `scratch_clear`, or `residency`. It separates semantic work, ideal logical bytes, implementation
estimates and optional phase observations (`--run`). GGUF weight sizes reuse
`hipengine.quant.gguf`; block scales and quantization metadata are included.
Example descriptor for a synthetic Q4_K matrix:

```json
{"family":"dense_matmul","phase":"decode","rows":4,"input_features":256,
 "output_features":64,"ggml_type":12,"activation_bytes":2,"output_bytes":2,"row_tile":1}
```

`row_tile` declares shared-weight reuse across rows; omitting it leaves the
implementation estimate unknown. Optional `padded_rows`, `intermediate_bytes`
and `intermediate_consumers` account for padded work and materialization.
`selected_experts` additionally requires actual `expert_rows` counts, not a
uniform routing assumption. For `kv_append`, supply `appended_positions`,
`existing_positions`, `bytes_per_position` (K plus V), and, if known,
`relocated_positions`. Attention reads are excluded from append traffic.

For `scratch_clear`, declare per-update `required_clear_bytes`, optional
`cleared_bytes`, a positive `updates` count, and `role`: `discardable_scratch`,
`required_initialization`, `security_clear`, or `unknown`. Only excess clears
with role `discardable_scratch` raise PERF019. These are caller-supplied lifetime
and extent declarations, not automatic memset observations. For example:

```json
{"family":"scratch_clear","phase":"decode","required_clear_bytes":64,
 "cleared_bytes":4096,"updates":3,"role":"discardable_scratch"}
```

For `residency`, supply a nonempty `owner` generation identity, positive
`required_bytes`, optional `resident_bytes`, and `role`: `shared_immutable`,
`staging`, `sharding`, `request_state`, or `unknown`. Excess declared capacity
raises PERF017 only for `shared_immutable`. The `residency_capacity` result is
storage capacity, not traffic; logical traffic estimates remain null. This does
not automatically attribute allocations or establish overlapping lifetimes.

```json
{"family":"residency","phase":"decode","owner":"weights-generation-1",
 "required_bytes":1024,"resident_bytes":2048,"role":"shared_immutable"}
```

These descriptors do not prove launch tiling or DRAM traffic. Phase-wide
observations remain separate from operation estimates; missing copy/counter
bytes stay null. A scoped `tradeoff` object with `reason` and `evidence` suppresses
only the advisory, never byte accounting. Worked examples and their assumptions
are in `audit/fixtures/perflint/traffic-examples.json`.

## Diagnostic controls

`capture --census-no-hooks` runs the same warmed public workload without method
wrappers or markers. Compare independent before/after controls with an
owner-counting or profiled arm; never mix their timing and structural counts.

`capture --census-mutation` accepts `serial_rows`, `intermediate_roundtrip`,
`warm_allocation`, or the `required_output` copy control. These process-local
mutations are restored on exit and cannot be selected through the product API.
They are collector tests, not performance candidates. Copy markers declare the
buffer role and size; the parser also requires correlated D2H/H2D activities.
Declared logical bytes are not hardware-measured DRAM traffic.

## Coverage and interpretation

- HIP launch API calls, graph submissions and actual device dispatches are
  different metrics. A graph can reduce host calls without reducing GPU work.
- Copy activity count is not all explicit copy calls. Small copies can run as
  kernels. Missing byte fields remain null; no HIP copies does not mean no UMA
  migration, coherency traffic or DRAM reads.
- Live allocation capacity and total allocation traffic are separate. The
  capture includes existing tracked-memory snapshots and loaded build hashes.
- Coarse owner submissions are not compute FFI entries. FFI, successful
  compilation counts, process-wide library loads and DRAM traffic remain unavailable.
  Explicit capture records `build.compiler_process_attempts` and
  `build.library_load_attempts` through module-local proxies on
  `hipengine.core.build`, only on threads inside measured owner windows.
  Compiler attempts include version probes; load attempts include failures.
  Cached resolutions do not count as new loads. Other loaders and work outside
  those thread windows are not covered. Missing fields in older captures stay
  unknown; zeros apply only to this collector's scope. The proxies are restored
  on exit and are not installed by normal inference or `--census-no-hooks`. Intermediate roles are available only for
  explicitly tagged diagnostic copies; untagged traffic stays unclassified.
- Same-schedule output repeat and completed counts are smoke checks, not a
  replacement for execution-profile numerical and ownership evaluation.
- Synchronization and warm allocations are facts to investigate. Necessary
  publication, pool growth, resource constraints and recovery are legitimate.

Rules live in `hipaudit/perflint/rules.py`; each has a version, required
observations, next action and legitimate exceptions. Add bad, repaired and
legitimate-control tests before adding a rule. To demote or remove a noisy rule:

1. Retain the triggering case and its expected behavior in the replay corpus.
   Inspect `by_rule` errors alongside per-case adapter limitations; known fixtures
   do not estimate field prevalence or engineer time saved.
2. Narrow the detector, reduce its confidence, or remove its emission at the
   owning adapter. Preserve existing numerical and ownership checks. Do not
   replace a retired warning with a global execution allowlist.
3. Run the affected detector tests and replay corpus, and record the decision,
   corpus hash and before/after results in an immutable worklog entry. Preserve
   historical rule IDs in old evidence; do not reuse them for a different rule.

Findings never become a runtime capability gate. Synthetic fixtures establish
parser/detector behavior, not GPU coverage. See the
[implementation plan](../docs/campaigns/PROCESS-EFFICIENCY/PLAN.md) for remaining
first-pass milestones and acceptance criteria.
