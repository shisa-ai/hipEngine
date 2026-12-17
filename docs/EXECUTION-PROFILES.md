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
| `fast` | Opt-in. Routes that pass the operator gate but have not yet run the model gate. | Production plus those routes. Never a default; throughput is reported as `fast`. |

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
