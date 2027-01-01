---
status: normative
owns: RED/GREEN workflow, oracles, fixture policy, GPU-test guards, test naming and discovery, and validation tiers.
---
# Testing

Rewritten 2026-12-11 (lead decision). Command recipes (the strict-teacher
evaluator, targeted examples, the GPU smoke bundle, the INT8 KV gate) are in
[`reference/TESTING-RECIPES.md`](reference/TESTING-RECIPES.md). Numerical
quality gates are in [`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md) §4.

## 1. Posture

A change that compiles, launches and gets faster can still be wrong. Any test
that touches math makes at least one numerical assertion, not only structural
ones. Correctness of control and ownership (who owns which token, position,
KV page and state) is exact in every profile.

## 2. RED / GREEN

1. Name the oracle and tolerance.
2. Write or update a targeted test that fails first (reproduce the bug for a
   regression).
3. Make the minimal change that passes.
4. Run the tier in §6 that covers the change.

For a performance rewrite within an existing contract, run the independent
numerical and route tests first. Extend missing coverage; do not manufacture a
failure for equivalent behavior. For other exceptions explain why in the commit.

Investigate relevant failures and fix regressions you introduced. If attribution
is uncertain, compare with the parent or another appropriate ancestor under
matched conditions. Record unrelated, pre-existing failures and continue. If a
failure blocks validation, resolve it or report what remains unverified. A
matching test name alone does not establish cause.

**A guard must exercise what changed.** A keep/kill decision must read the
metric of the phase the change acts on (prefill change, prefill number). An
automated loop's test list must include the tests that own the changed
kernel's arithmetic.

### Test the handoff

Choose the case that could distinguish the new behavior from the old one.
These examples extend the relevant tier in §6; they are not a matrix to run
for every change.

| Change | How to expose a missed transition | What to assert |
| --- | --- | --- |
| Shared buffers or slots | Alternate two owners, cancel one, then reuse its slot. | The survivor keeps its own state and the next occupant sees no stale rows. |
| Queue or lifetime transfer | Pause a controlled driver after dequeue but before the next owner records the work. Submit or cancel concurrently. | Capacity stays reserved until start or retirement. Expired waiting work never runs. |
| Commit or replacement | Inject failure immediately before and after publication. | No lost or repeated tokens. Old storage survives a failed replacement. Resume only from proven valid state. |
| Response lifecycle | Fail formatting after generation or drop a stream before its first event. | One terminal request outcome and one cleanup, even if engine work finished. |

Prefer barriers or a stepped fake driver to sleeps for a specific race. For
live tests, assert the condition as well as the answer: draft cycles for
speculation, actual width and overlap for competing groups, replay rather
than capture, or a deadline that really expired after admission. A request
flag alone proves none of these. If the route cannot run, report the missing
coverage; ordinary fallback is not a pass for the requested mechanism.

## 3. Oracles

In order of preference:

1. Float64 NumPy in `hipengine/kernels/cpu_reference/`. This is the operator
   gate's reference.
2. An existing known-good kernel, when splitting or porting one.
3. A framework oracle (torch/HF), only outside the hot path and only in
   optional test tooling.
4. A small golden fixture under `tests/fixtures/`, generated from an oracle,
   never from the candidate.

A new kernel is never its own oracle. `strict` is a debugging oracle for
bisection, not a quality bar.

## 4. Fixtures

Commit small JSON fixtures with dtype, exact inputs and tolerance. Cover edges
over time: masks, odd sizes, partial rotary, non-power-of-two lengths, one
token. Never commit weights, raw `rocprofv3` CSVs, large logit dumps or
terminal logs. Check fixtures with `python3 scripts/check_fixtures.py`.

## 5. GPU tests

- Every test that calls HIP, `hipcc` or a GPU kernel has an availability guard
  (`ctypes.CDLL("libamdhip64.so")` plus `pytest.skip`), so CPU-only CI skips it.
- **Two ROCm stacks cannot share a process.** When the torch extra ships its
  own ROCm, loading it after hipEngine's HIP runtime fails with an `OSError`
  that `pytest.importorskip` does not catch. Use
  `from tests._rocm_guard import torch_or_skip`.
- New or ported kernels: operator gate, plus one `rocprofv3 --kernel-trace`
  run showing the kernel executed under its expected name (prebuild first; see
  [`OPTIMIZATION.md`](OPTIMIZATION.md) §4).

## 6. Validation tiers

Run the narrowest tier that covers the change.

| Scope | Run |
| --- | --- |
| Docs | Re-read the change; `python3 scripts/docs/check_all.py`. |
| Iteration or local tooling | Targeted tests and affected modules; check the hypothesis with the cheapest relevant measurement. |
| Landing shared code, registry or dispatch changes | Cover affected consumers and run the default unit tier (`uv run pytest`) once per completed unit. |
| Landing a kernel | Operator gate + targeted GPU test + one kernel trace; verify public dispatch and performance per [OPTIMIZATION.md](OPTIMIZATION.md). |
| Promoting arithmetic | Apply [EXECUTION-PROFILES.md](EXECUTION-PROFILES.md) §4 to the exact combined plan. |
| Server / product surface | Targeted tests + one real request through `hipengine serve` or `LLM.generate()` confirming the intended route ran. |
| Milestone or release | `uv run pytest --suite all`. |

After an isolated failure in a broad run, rerun only the failing nodes and the
changed test file. Rerun the full suite only when the fix touches shared
infrastructure or many unrelated tests failed.

CPU bundle for non-GPU changes:

```bash
python3 -m compileall -q hipengine tests scripts
uv run pytest
python3 scripts/check_fixtures.py
python3 scripts/smoke.py --mode registry
```

## 7. Test naming and discovery

Test modules are named `test_<tier>_<subject>.py`. The tier describes what the
test executes:

| Tier | Contract |
| --- | --- |
| `unit` | Bounded CPU logic, synthetic inputs or small fixtures; no GPU, JIT, live model, service or network. |
| `integration` | Process, service or concurrency boundaries, including fake executables. |
| `gpu` | Device execution or device-code compilation, with availability guards. |
| `benchmark` | Actual timing or profiling protocols. |
| `live` | Real weights, live services or external data. |
| `slow` | Exhaustive matrices, soak and long-context runs. |

When contracts overlap, pick the more demanding tier. `uv run pytest` runs only
the unit tier. `--suite <tier>` opts into another tier, explicit file or node
arguments always run, and `--suite all` runs everything. Do not classify by
product-name substrings or add filename exclusion lists.
`python3 scripts/check_test_tiers.py` checks names and unit-to-non-unit
imports.
