---
status: normative
owns: Execution profiles, what is exact in every profile, the production quality gate (operator gate plus model-quality gate), and promotion.
---
# Execution Profiles and the Production Quality Gate

Rewritten 2026-12-11 (lead decision). Section numbers cited by older worklogs,
artifacts and code comments refer to the previous version, kept at
[`archive/EXECUTION-PROFILES-2026-12.md`](archive/EXECUTION-PROFILES-2026-12.md)
together with its dated per-model decisions.

**What changed and why.** The previous gate promoted arithmetic only if its
logits stayed within mean KL `1e-3` / top-1 `99%` of the `strict` trajectory.
On deep MoE + recurrent + sparse-attention models that is a bit-exactness test
in disguise. A pure-FP32 reorder with `2.9e-7` relative error measured 9.6-nat
max KL on Qwen4-35B-A3B. llama.cpp's own output agrees with hipEngine strict on
only ~95% of top-1 tokens. The gate rejected every matrix-core kernel and
boxed optimization into sub-1% tweaks
([analysis](ANALYSIS-OPTIMIZATION-GAP.md)). Production quality is now judged
the way the model is used: operator accuracy against a high-precision
reference, plus model-level likelihood and task quality. Strict-relative KL
and top-1 remain diagnostics.

## 1. Profiles

| Profile | Use | Arithmetic |
| --- | --- | --- |
| `production` | **The default.** Serving and all performance work. | Any arithmetic that passes the quality gate (§4). Width- and shape-specific kernels allowed. |
| `strict` | Debugging, bisection, regression localization. | The registered reference arithmetic for the model/quant/KV/backend. Bit-stable for the same request and schedule. |
| `batch_invariant` | RL, evals, reproducible serving. | Any validated arithmetic that gives the same fixed-seed result across slots, neighbors, widths, admission order, cancellation and compaction. May alias strict. |
| `fast` | Opt-in. Routes that pass the operator gate but have not yet run the model gate; may alias `production` for a model whose route was promoted. | Production plus those routes. Never a default; throughput is reported as `fast`. |

Every profile keeps exact ownership (§3) and same-schedule determinism.
Execution profile is orthogonal to model representation. Weight quant, KV
storage, sampling, approximate routing and speculative acceptance are separate,
explicitly reported product choices. A profile never changes them silently.

## 2. Capability admits; evidence selects

- **Capability is the only admission question.** A request runs when its
  kernels implement the semantics, backend, architecture, geometry, quant, KV
  layout and bounds, and memory fits. Those are the only refusal reasons, and a
  refusal names the one it hit. Untested is not failed.
- **Never key admission or plan selection on identity.** A model name, path,
  SHA-256, revision, tensor-inventory digest or list of known-good combinations
  is provenance, never a gate.
- **A new geometry inherits its family's production plan.** A new model in an
  existing architecture family (for example a second `qwen4exp` geometry) gets
  the family's production plan wherever the kernels support its shapes. Run the
  model gate on it as follow-up work; do not quarantine it in `strict` first. A
  concrete shape the kernels do not support falls back per scope, and that
  fallback is reported.
- **An explicit request runs or fails loudly.** Naming a profile with no plan
  for the combination is an error that names the missing plan. Resolving it
  quietly to `strict` is not allowed. A recorded observed failure (§5) is the
  one legal reason to withhold a registered production route, and the record
  names the command that clears it.
- **Selection among admitted paths** prefers the fastest route that has passed
  the gate for that profile.

## 3. What is exact in every profile

These are control-plane and ownership semantics. A mismatch is a bug, never
"numerical drift".

| Surface | Exact requirement |
| --- | --- |
| Request identity | `request_id <-> slot <-> physical row` maps and response routing are correct at every transition. |
| Token ownership | Prompt slices, current token, generated-token accounting, stop handling and output queues never cross requests. |
| Positioning | Token positions, context lengths, RoPE positions, causal visibility and graph position publication. |
| Masks | Active, causal, finish, eviction, rollback, sparse-retirement and verifier-parent masks. |
| KV metadata | `KVLiveSpans`, page ownership, append destination, live count, base offset, token position, eviction, commit and rollback. |
| Stateful ownership | Conv/GDN/SSM and recurrent state indexed by the right request and layer through admission, cancellation, compaction and width changes. |
| Graph/dispatch metadata | Resolved profile, variant manifest, graph bucket, row maps and fallback decision match the run. |
| Sampling accounting | Per-request RNG stream, seed ownership, accepted-token count and speculative transaction accounting. |
| Lifecycle | Allocation ownership, teardown, reclaim and stale-pointer protection; leak-free. |
| Failure containment and group eligibility | See [`reference/EXECUTION-OWNERSHIP.md`](reference/EXECUTION-OWNERSHIP.md). |

Production may differ from strict in intermediate values, KV and recurrent
**values**, reduction and softmax association, fused-expression contraction,
logits and generated IDs at near ties, and MoE expert or sparse-index choices
caused by upstream rounding. It must never differ in ownership, valid ranges,
finiteness, or scatter/gather maps. Production promises isolation, not
cross-width equality: a neighbor or inactive row can never affect a request's
state. `batch_invariant` adds equality across compositions.

The prefill split schedule is part of the execution schedule. Bit-equality in
`strict` and `production` holds only for the same split. Cross-split equality
is diagnostic; `tests/test_live_qwen35_gguf_chunked_prefill.py::test_split_prefill_divergence_boundaries_are_unchanged`
pins the known split-dependent shapes.

## 4. The production quality gate

Two parts, run at different cadences.

### 4.1 Operator gate (before ranking a kernel)

Compare the kernel's output with a float64 NumPy reference
(`hipengine/kernels/cpu_reference/`) on the same quantized inputs. The
reference applies the same declared weight dequantization and, when the kernel
quantizes activations (for example Q8_1 for integer MMQ), the same activation
quantization.

| Arithmetic class | Bound on relative L2 error vs float64 reference |
| --- | --- |
| FP32 operands, FP32 accumulate (incl. reordered reductions, split-K, chunked or row-split recurrence) | `<= 1e-5` |
| F16 operands, FP32 accumulate | `<= 2e-3` |
| BF16 operands, FP32 accumulate | `<= 8e-3` |
| Integer MMQ with declared activation quantization, vs a reference applying the same quantization | `<= 1e-5` |

Compare at the declared output boundary. For a BF16 store from an FP32
accumulator, form the independent float64 product, then apply the declared
final conversion (FP32, then BF16 round-to-nearest, ties-to-even) **to the
reference only**. Apply the operand-class bound to that comparison. Also
report relative L2 and max-abs against the unrounded product to expose total
error. A bound below half a BF16 step (2^-9), such as `1e-5`, is finer than the
stored value can show: a correct sum next to a rounding boundary may be stored
one step away from the reference. There, measure how far the unrounded
reference lies from the nearest sum that rounds to the stored value
(`tests/_quantized_operator.py`). Do not round intermediate sums, change the
class to BF16 for an F16 multiply, or round the candidate again. Keep an independent check of the
unrounded accumulator when the operator exposes it.

Require finite outputs and report max-abs error. Cover the declared shape
range: extremes, representative interiors, tile boundary ±1 and ragged tails
where supported (for example 1, 7, 33 and 4,096 rows on general kernels).
Exercise selection and the registered strict fallback outside specialized
ranges. A kernel outside its class bound has a bug or the wrong declared
class. Fix it or declare it honestly; do not loosen the bound per kernel.

Check each variant before ranking. Incomplete diagnostic probes may guide
work but cannot establish correctness or speed. Confirm retained gains end to end.

**Soak tooling for near-bound kernels.** A deterministic fixed-shape gate can
pass while fresh inputs occasionally exceed the class bound.
[`scripts/operator_gate_soak.py`](../scripts/operator_gate_soak.py) runs
thousands of fresh seeded inputs through a representative quantized linear
operator gate, records each check's normalized margin, and reports the tightest
margin plus per-check and per-run failure probabilities with confidence
intervals. The reusable margin recorder and exponential-tail estimator live in
`hipengine.benchmark.operator_soak`. The soak is diagnostic evidence, not a
replacement for the fixed-shape gate; report the kernel, shapes, fresh-input
distribution, oracle and class bound with the result.

### 4.2 Model-quality gate (at promotion, not per iteration)

Run once per model/quant/backend when a route is promoted to `production`
(default) or a quality claim is made. Production is compared with `strict` on
the same artifact, quant and KV policy.

| Check | Binding requirement |
| --- | --- |
| Gold-text likelihood | Teacher-forced NLL over committed gold text (hand-written answers to the canonical category suite, `benchmarks/prompts/quality-gate-gold-v1.jsonl`, 14 more mixed Japanese and English texts in `quality-gate-mixed-extra-v1.jsonl`, 12 more English and 12 more Japanese ones in `quality-gate-general-extra-v1.jsonl`, plus the long retrieval suite `benchmarks/prompts/qwen4exp-long-retrieval-v1.jsonl` for long-context models). Mean ΔNLL (production − strict) `<= 0.005` nats/token overall (≈0.5% perplexity) and `<= 0.02` in every category. |
| Task battery | Compare each applicable task separately, on identical requests. Use the paired retest below for sampled tasks (code, tools, instructions, math, vision). Long-context retrieval must preserve or improve the number of correct gold answers versus `strict`. Exact contracts still bind on the first miss. |
| Determinism and finiteness | Three identical repeats under the same schedule; finite logits and state. |
| Ownership | Every §3 surface exact under the applicable dynamic scenarios (ragged lengths, neighbor substitution, cancellation, width transitions). |

**Paired task retest.** Per task, count strict-only passes minus candidate-only
passes. A loss within one item or 2% of the sample, whichever is larger, passes.
A larger loss is `unclear`: inspect the changed answers and freeze one additional
representative set of unseen items before scoring either arm. Keep the same
settings and task mix within that task. Pool both sets. Pass within the pooled
allowance; fail if the loss exceeds the allowance on both independent sets.
Only a pooled miss without replication stays `unclear`. For that task, freeze
a third independent set before scoring either arm. Pool all three samples:
pass within the pooled allowance, fail above it. That decision is final.
Do not reuse requests, discard items or sample until green. See
[task evals](reference/MODEL-EVALS.md) for commands.

**Other outputs.** Apply the checks that match the product. Do not require
text likelihood from a model that produces no text. Before comparing, freeze
representative inputs, independent labels, slices and tolerances justified by
user-visible quality, not the last kernel's rounding. Check the same artifact
and preprocessing against the reference, overall and on each declared slice:

- Retrieval embeddings: query a multi-document corpus with labeled relevance
  and hard negatives. Preserve top-1 retrieval and mean reciprocal rank. A
  single embedding cosine or MaxSim delta is diagnostic, not a ranking test.
- Speech recognition and OCR: preserve word or character error rate by language
  and input condition. For synthesis, check intelligibility and speaker identity
  on held-out audio and compare listening samples blind for artifacts.
- Forecasts: preserve the declared error metric by series group and horizon
  on held-out future windows; check coverage for predicted intervals.

Use no regression unless a justified margin was declared in advance. Missing
labels or an inconclusive comparison leaves promotion pending. Keep the operator,
finite-output, repeatability and ownership checks in every case.

**Real change or rounding.** Rounding pushes the scores of different texts both
ways; a real change keeps pushing one way. The tool prints each mean with a 95%
margin, taken from how much the texts of the category differ, and one of these
readings:

| Reading | Meaning | What to do |
| --- | --- | --- |
| a real loss, above the limit | The whole interval is above zero, and the mean is above its limit | Find the cause |
| a small loss beyond rounding, within the limit | The interval is above zero, the mean within its limit | Nothing; watch it if it grows |
| better, beyond rounding | The whole interval is below zero | Nothing |
| no more than rounding | Zero is inside, and a loss above the limit is not | Nothing |
| unclear, needs more texts | Zero is inside, and so is a loss above the limit | If the check failed, add texts |

The reading never decides: the limits above do. When a category fails and reads
`unclear`, investigate and extend the sample without waiting for approval.
Freeze an unused set before scoring, add it as a further `--gold` file and
count all texts regardless of outcome. Report both results. A miss still fails. One change in
twenty that is only rounding still reads as better or worse. Two texts settle
nothing, because their margin is 13 standard errors.

Gold files after the first count fully for their category. In the overall mean,
each category keeps the weight it has in the first file, so more texts in one
category do not dilute a loss in another. The repeats for determinism run the
first file and the retrieval suite only.

Both overall and per-category limits apply. A better mean cannot offset a
failing category. Report alongside, never as the decision: NLL of the same GGUF
under llama.cpp, or of a BF16 teacher where available. A gap of more than 1%
against llama.cpp on the same GGUF triggers a bug hunt in both of our profiles.
Matched external quality can support a lead review of a disputed result; it
does not waive a failed or missing internal check.

**Tooling.** [`scripts/quality_gate.py`](../scripts/quality_gate.py) is the
clearing command for the likelihood, retrieval, determinism and finiteness
checks. It teacher-forces both profiles through the gold answers in
`benchmarks/prompts/quality-gate-gold-v1.jsonl`,
`quality-gate-mixed-extra-v1.jsonl` and
`quality-gate-general-extra-v1.jsonl` (hand-written answers, so neither arm's own
output defines the gold) and the long retrieval suite. Both this runner and
`scripts/nemochonk_quality_gate.py` spawn a fresh process per arm and share
the encoded inputs. Exit 0 means the checks run passed, 1 a failure and 2 a
usage or capability error. `--limit` or fewer than three repeats yields a
screen (exit 3 if otherwise clean, `passed: false`). Ownership and
the rest of the task battery are not covered by the tool; the report lists them
under `not_covered`. [`scripts/model_evals.py`](../scripts/model_evals.py) is the
clearing command for the battery's tool calls, code, math and instructions,
including Japanese ones: run it against a `strict` and a `production` server,
then `compare` ([how](reference/MODEL-EVALS.md)).

```bash
uv run python scripts/quality_gate.py --model <gguf path> --output <report.json>
```

**Changes to prompt processing.** Most gate texts have prompts of 40 to 160
tokens, and answers are scored one token at a time. Kernels that start at longer
prompts run only in the retrieval suite, whose answers are too easy to show a
small loss. For those, also run the same texts behind earlier turns of
conversation, which gives prompts of about 800 to 1,260 tokens:

```bash
uv run python scripts/quality_gate.py --model <path> --no-retrieval \
  --gold benchmarks/prompts/quality-gate-long-history-v1.jsonl --output <report.json>
```

**Cross-quant normalization.** Before setting a target against an external
quant file or a publisher's headline, re-score every candidate file on one
fixed teacher-logit fixture with one engine build using
[`scripts/quant_quality/cross_quant_eval.py`](../scripts/quant_quality/cross_quant_eval.py)
(scoring core: `hipengine.benchmark.cross_quant_eval`). The report records each
file's full SHA-256, eval-set identity, engine build and top-k KL/top-1/PPL plus
teacher mass; it is diagnostic comparison evidence, not a replacement for the
model-quality gate above. Never compare a local number with a publisher-printed
number from a different eval set, scored-position rule, top-k or engine build.

**Position-bucketed diagnostics.** Teacher-forced evaluators report per-position
KL, NLL and top-1 agreement in the shared half-open buckets `0-16`, `16-64`,
`64-256`, `256-512` and `512+`, with per-category/domain summaries and
deterministic 95% percentile bootstrap intervals
(`hipengine.benchmark.position_buckets`). The same helper aligns a long window
with a fresh short cut of the same last-N target tokens and reports window, cut
and delta buckets; matching target token IDs are checked when present. The
teacher-fixture CLI exposes `--include-per-position`, `--window-sequence` and
`--cut-sequence`; top-k teacher truncation is reported explicitly and
free-running decode is not used for the comparison. These buckets are
diagnostic localization evidence beside the aggregate model-quality gate, not
a replacement for its binding limits.

**Output identity.** In every arithmetic-changing experiment, including
screens, staged runs and held-out comparisons, do not reject a candidate on
cross-arm differences in text, token IDs, logits or state values. Record them
for debugging. Require identity only when testing `strict` reproducibility or
an explicitly exact rewrite. Check the candidate's own repeated runs, task
answers against gold, and §3 invariants separately. A timing result alone
cannot certify production quality, even if both outputs are identical.

**Diagnostics, never decisions.** Strict-relative KL, top-1 agreement, and
free-running generated-ID equality are reported because they localize drift and
bisect bugs. A large KL from a small operator error usually means a discrete
choice flipped (router top-k, sparse index). That is expected on hybrid MoE
models and is not a quality loss unless NLL or tasks move.

## 5. Promotion and rejection

**Promote.** Measure the operator-correct, faster route explicitly in `fast`.
Batch compatible wins and qualify the final combined plan once, including
long history for prompt changes. Verify the intended route ran. Promote after
§§3–4 pass and the gain holds against the incumbent. Recheck affected evidence
if the plan changes. Preserve required fallbacks; log temporary rollback or
bisection routes in [`REFACTOR.md`](REFACTOR.md). There is no minimum gain.
By campaign close, promote each retained win or record the specific blocker,
evidence and next clearing command. Do not leave it indefinitely in `fast`.

**Reject or withhold** only for a concrete, recorded reason:

1. any §3 ownership mismatch, neighbor contamination, or invalid commit,
   rollback, eviction or sampler accounting;
2. NaN/Inf, or nondeterminism under an identical schedule;
3. an operator-gate failure for the declared class;
4. a model-gate failure: ΔNLL or task battery outside §4.2;
5. benchmark gaming (prompt-, token- or fixture-conditioned behavior; see
   [`BENCHMARK.md`](BENCHMARK.md)).

A withheld route records the failing artifact and the command that would clear
it. Missing evidence leaves promotion pending; it does not reject the idea or
block users of the existing plan. If standard tooling cannot run, name the
missing adapter or coverage, implement it or supply equivalent reproducible
evidence under the same criteria. Report unresolved coverage; do not claim a
pass or create an identity allowlist.

## 6. Registry and runtime

Execution profile is a selector over the `(backend, layer, quant, variant)`
registry, **not a fifth axis**. At construction the profile resolves to an
immutable variant manifest: the selected variant per layer and shape bucket,
the strict fallback per production variant, the graph bucket policy, and a
stable manifest hash. Dispatch and graph capture consume the manifest. Hot
paths never branch on `profile`, `backend` or `quant`.

Public selectors: `LLM(..., execution_profile=...)`, server
`--execution-profile`, and `HIPENGINE_EXECUTION_PROFILE`. Every plan names
registered `(backend, layer, registry_quant, variant)` keys, verified before
construction. Absent scopes are recorded as strict selections. Artifacts and
serving metadata record the profile, the manifest hash and any per-scope
fallback with its reason.

Existing GGUF binders write process-wide environment settings. Use one profile
per model-owning process.

## 7. Related

- [`OPTIMIZATION.md`](OPTIMIZATION.md): the optimization loop that uses the
  operator gate.
- [`TESTING.md`](TESTING.md): test tiers and RED/GREEN.
- [`reference/EXECUTION-OWNERSHIP.md`](reference/EXECUTION-OWNERSHIP.md):
  failure containment and group eligibility.
- [`reference/TESTING-RECIPES.md`](reference/TESTING-RECIPES.md): the
  strict-teacher evaluator and other recipes.
