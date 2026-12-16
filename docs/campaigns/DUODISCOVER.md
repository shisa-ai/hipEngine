---
status: current
owns: Single-desktop comparison of standard and fidelity-checked optimization for Inkling Mini and Qwen4 across coding configurations.
---
# DUODISCOVER: paired optimization searches on gfx1151.local

**Inkling Astra pair complete.** [Results and recommendation](../ANALYSIS-DUODISCOVER-RESULTS.md). Does checking a cheap
benchmark's predictions help a worker deliver a faster correct engine at the
same elapsed active time? Does that benefit depend on the coding configuration?

## Inkling pilot on the desktop

Run the first pair with persistent Jouzu `office-pool/gpt-6.3-astra` at
`medium`. There is no time or token cutoff. Compare the last confirmed result
at 1, 2 and 4 active hours per arm, then compare the final nominations separately.
Stop each search at matched parity or documented exhaustion of viable mechanisms.
Carry a finished result forward at later checkpoints and flag it as finished.
Do not interpolate future wins into earlier checkpoints. Keep everything local.
The office-pool DeepSeek 1214 replication uses `xhigh`, fresh sessions and
reversed opening order ABBA. Its frozen control predates adoption.

Use the Inkling implementation at `172205187` rather than the coordinator's
`main` tree. Create identical history-free private clones without the study
notes or their index links. Use Bubblewrap instead of Podman: private PID and
mount namespaces, writable checkout and private state, read-only toolchain,
weights and common evidence. Allow networking and the render and KFD devices.
Network access is not an air gap. Do not mount host credentials or other
checkouts. Keep the provider key outside the sandbox.

The randomized opening order is BAAB. Use one-hour exclusive windows, reversing
the order for the next block. Hand off at a safe boundary and record overruns.
Charge both workers for launches, model latency, compilation and failed attempts.
Archive timestamped RPC events, tool results, session histories, git revisions
and window boundaries outside the other worker's view. Never commit raw traces.
The general design below applies except where this pilot specifies otherwise.

### Frozen Inkling protocol

The matched HTTP baseline found the largest decode deficit at 47 tokens,
not 32K. Minimize production `decode_ms_per_token` at 47, confirm at 575
and seek llama.cpp parity at both. Allow Inkling decode execution, kernels,
dispatch, tests and experiment records. Protect decode and first-text time
at 47, 575, 2057, 8192, 16384 and 32768 and on reserved inputs. Reject
median regressions above 2%. Require savings above both 2% and the full
native repeat range divided by its median. Keep 32K as the coordinator's
historical guard series, not the short-decode score.

Both private `search` branches start at `30a296427`, with TheRock HIP
7.15.26333, two hardware queues, Bubblewrap and Jouzu `240cf3c1`. Use
`~/duo-1215/` on gfx1151 for the private run record. `weights.sha256`
pins Unsloth mainline UD-Q4_K_M. `http.sh` runs the matched comparator
at llama.cpp `e1d0e16` with one warmup and four alternating measured pairs.
`evidence/README.md` fixes the commands. Use one greedy stream, cache reuse
and speculation off, 33024 context and 128 output tokens. Measure first text
to stream close over 127 intervals. Keep `heldout.json` private until replay.
Its SHA-256 is `67ca44587003761c5413d97c1a7336104bea43949059f04f5eeed674943014b8`.

## Wider study (not launched)

| Inference workload | `gpt-6.3-astra` medium | `dsv4.1 1017` xhigh (optional) |
|---|---|---|
| Inkling Mini | A and B | A and B |
| Qwen4 | A and B | A and B |

Run four independent searches with Astra, eight total if the second configuration
is included. Each cell is a separate matched pair. Freeze the procedure before
scoring either workload. The [research note](../ANALYSIS-DUODISCOVER.md)
explains the hypothesis. For replication, use the frozen pre-adoption control,
not the [current loop](../OPTIMIZATION.md), which now includes DUODISCOVER.

## Freeze before launch

The coordinator fills this record on `main` before either worker starts. Use
the resulting commit as the common base and record its hash in both run logs.

| Decision | To record |
|---|---|
| Target per workload | Profile the base. Choose one high-gap stage per inference model and fix its scope, files and objective across all workers on that workload. |
| Workload | Model and shard checksums, quant, profile, prompt set, token counts, concurrency, seeds, primary end-to-end time in ms and timer boundaries. Reserve unseen prompts and nearby shapes for replay. |
| Protocol | Exact host wrapper, public API, profiling, test and quality commands; warmups, cache policy, comparator and regression limits. Keep the evaluator outside the editable scope. |
| Environment | Desktop memory, firmware, power, ROCm/compiler, image digest, OS, queues and background load. |
| Resources | Verify exact provider/model IDs and reasoning settings. Fix tools, context, active time, intervention and outage rules across runs. Match token/spend caps within pairs and record any early stops. |
| Decision threshold | Minimum worthwhile relative time saving and per-host repeatability floor from baseline runs, fixed before seeing candidates. |

Calibrate repeated native and container baseline runs on the idle desktop.
Use final replay warmups and compare median, spread and route. Resolve any
systematic container difference beyond baseline noise. Obtain launch approval.

## Independent searches

Use `duodiscover/<workload>/<coder>/<arm>` branches from the frozen base.
Proposed setup: fresh rootless Podman containers with one pinned image,
read-only weights and private clones, build caches, scratch and agent sessions.
Give workers the same task and evidence. Keep campaign notes, other branches
and live findings out of worker context. Give only B the extra instructions.
Log any crossover or human intervention.

| Arm | Branch suffix | Instructions |
|---|---|---|
| A: control | `control` | Follow the frozen optimization playbook as usual. Existing screens and sweeps remain available. No mandatory proxy tracking. |
| B: modified | `yardstick` | Follow the same playbook plus the search procedure below. Charge all replay design, tooling and calibration to B's budget. |

Randomize pair order and the starting arm per pair. Alternate equal exclusive
windows in ABBA or BAAB order. Stop inactive workers and release GPU allocations
before handoff. No concurrent builds or coding-model inference on the desktop.
Charge planning, model latency, compilation, failures and retries to active time;
exclude only scheduled inactivity and agreed outages. Keep the same gap, pivot,
operator, end-to-end and route checks in both arms. A sweep explores parameters
within one mechanism; it does not reset the three-flat-iteration rule.

### B only: test the benchmark as well as the code

1. Choose a mechanism and a cheap replay together. State what traffic, shapes
   and dispatch costs it preserves. Measure elapsed cost against full evaluation.
2. Run bounded sweeps of legal variants. Check correctness before ranking.
   Record candidate hash, replay version, score and time in local scratch.
3. Confirm promising candidates on the real workload. For each sweep with
   rejected but correct variants, randomly sample one for a full check as well.
   Record the seed and any missed winners. Never keep a proxy-only gain.
4. After each full check, compare rankings for matched snapshots under the same
   replay and workload. Use the [noise and rank test](../ANALYSIS-DUODISCOVER.md#how-to-test-fidelity-without-adding-a-production-gate).
   Keep untested results provisional. If a validated ranking fails with enough
   evidence, stop using it. Rebuild and recalibrate or evaluate directly.
   Report when the test lacked enough data or cost more than it saved.

## Freeze and replay each pair natively

At the end of its search, each worker nominates one committed, end-to-end confirmed
revision, or the unchanged base if none qualified. Record the exact hashes
before revealing results. No tuning after freeze. The coordinator runs the
same independent verification outside both search budgets.

- On `gfx1151.local`, build and warm base, A and B separately. Use all six
  orderings of the three builds once in randomized order, one measured run per
  build per block. Save raw times locally and report medians and paired spread.
- Repeat on the reserved inputs. Confirm the intended variant and fallback
  reason through `LLM.generate()` or `hipengine serve`. Apply the same
  [operator and model-quality checks](../EXECUTION-PROFILES.md) to both finalists.
  Report failures or missing evidence separately. Neither qualifies as a win.
- Compare within hosts. For each block compute `100 × (base_ms − arm_ms) / base_ms`
  and B's advantage `100 × (A_ms − B_ms) / A_ms`. Report median block contrasts
  and ranges per host. Never compare A on one machine with B on the other.

Call a pilot advantage only if the faster finalist passes all checks, improves
on base and beats the other eligible result beyond both preset thresholds on
the desktop without a held-out regression beyond limits. If a finalist fails,
report which arm delivered a usable change without claiming a speed comparison
against invalid code. Optionally repeat on the second gfx1151 as a separate
portability check. Report ties, missing data and host reversals explicitly.

## Comparison report

Extend the [results](../ANALYSIS-DUODISCOVER-RESULTS.md) on `main` after each replay. Include the frozen record, commands, hashes and a row per host, workload and coding configuration
for base, A and B. Follow [benchmark policy](../BENCHMARK.md) for published results.

Compare time to first confirmed gain, best confirmed time over active time,
correct candidates per hour, failed attempts, full evaluations and total cost.
Use the same passive timing records for both arms. Separate build, screening,
full evaluation and other work; mark missing data unknown. For B include proxy
cost ratio, resolved states, rank reversals, invalidations and missed winners.
Explain which decisions changed because of the proxy and whether it paid back
its setup cost. Recommend retaining, revising or dropping the extra process.

If both coding configurations run, subtract Astra's median B advantage from
DSV's for each workload in percentage points. Positive means B helped DSV more
relative to its own control. Report absolute finalist times, tokens, cost and
provider wait alongside that difference. Different reasoning settings prevent
attributing it to model capability alone. One run per arm cannot separate luck
from a repeatable effect. Repeat with fresh sessions and reversed order before
generalizing to model tiers. Integrate solutions only after comparison.
