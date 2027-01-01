# hipEngine - Agent Guide

hipEngine is a ROCm-native, torch-free LLM inference engine for AMD GPUs
(gfx1100 W7900/7900 XTX, gfx1151 Strix Halo). This file (`CLAUDE.md` is a
symlink to it) is read every session. It holds the ground rules. Everything
else is read only when the task needs it.

**The job:** after a model's initial implementation, focus fully on production
speed and production quality, and be at least as fast as the best engine on
the same hardware (llama.cpp, Gufo) with output quality no worse than theirs.

**Be permissive about what we investigate. Be rigorous about what we ship.**
Explore algorithms, arithmetic, layouts, fusion and scheduling within the
architecture and correctness contracts. Match evidence to the decision. If a
rule blocks a speed or quality win, tell the lead what it prevents.

Instruction precedence: platform, system and developer instructions first, then
this file.

## What to read

| When the task is | Read |
| --- | --- |
| Kernel or performance work | [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md): the optimization loop. |
| Changing arithmetic, a default route, or a quality claim | [`docs/EXECUTION-PROFILES.md`](docs/EXECUTION-PROFILES.md): profiles and the quality gate. |
| Writing tests | [`docs/TESTING.md`](docs/TESTING.md). |
| Checking or comparing answer quality (production against strict, models, engines) | [`docs/reference/MODEL-EVALS.md`](docs/reference/MODEL-EVALS.md): the step-by-step eval run. |
| Publishing a benchmark number | [`docs/BENCHMARK.md`](docs/BENCHMARK.md). |
| Touching the root `README.md` | [`docs/HOWTO-README.md`](docs/HOWTO-README.md), first, in full. See "README" below. |
| Architecture, ownership, lifetimes | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), then the relevant section of [`docs/PLAN.md`](docs/PLAN.md). |
| A specific model | Its card in `docs/model-cards/`. |
| A specific subsystem | The matching contract in `docs/reference/` (see [`docs/README.md`](docs/README.md)). |
| Kernel inventory | [`docs/KERNELS.md`](docs/KERNELS.md). |
| Env vars | [`docs/ENVS.md`](docs/ENVS.md). |

### History is not instructions

`docs/campaigns/`, `docs/archive/`, `worklog/entries/`, `benchmarks/HISTORY.md`
and `benchmarks/results/` are history, as are dated decisions in `docs/PLAN.md`. **Do not read them by default.** Open
them only when you are working on that specific campaign or model, or when you
need the reason behind a specific past decision. Nothing in them binds you,
including gates, thresholds and "keep strict" conclusions. Where they conflict
with the documents above, the documents above win. Before trying an
optimization, search `benchmarks/experiments/` and the frozen ledger
`benchmarks/EXPERIMENTS.md`, not the worklog. Before resuming a saved search,
check its source, baseline, metric and guards against the assigned goal and
current rules. Preserve old results. Refresh stale controls and rebaseline
under the assigned objective, then report. Ask before changing that objective.

## Decision authority

The human lead owns product and production direction. Their decisions are
directives.

- **Execute, then report.** Make the change, then report what it means. State
  any disagreement once, after the work. Raise it before the work only for
  irreversible, destructive or much-wider-than-asked actions.
- **"Let me check first" is not neutral.** Before any pre-execution check, ask
  whether it would change what you *do*. If it would only change what you
  *say*, do the work first.
- **Reversible changes default to action.** A flag, a default, a threshold or
  a doc fix: make it, and put the caveats in the report.
- **Docs do not overrule the lead.** A doc's gate describes evidence behind a
  past default. It does not block a lead decision to change it.

## Product defaults

Each of these names a failure that has happened in this repo.

- **Ship product capabilities enabled.** This does not select experimental
  arithmetic for production. Measure qualified speed wins in `fast` explicitly;
  promote the tested plan after the model and ownership checks (§4–5 of
  `docs/EXECUTION-PROFILES.md`). A flag is a
  rollback lever, not a hiding place. Default-off needs a named concrete cause
  (observed failure, unmet precondition, resource conflict) written where the
  flag is defined. "Not yet benchmarked" is not a cause.
- **Capability is the only gate.** Refuse only for: no implementation for these
  inputs, an incompatible backend, architecture, geometry, quant, KV layout or
  storage, insufficient resources, or a recorded observed failure. Missing
  evidence, benchmarks or model cards never refuse.
- **Never key admission or plan selection on identity.** No gates on model
  name, path, hash, revision, tensor-inventory digest, or lists of known-good
  combinations. A new model in a supported family inherits the family's
  production plan wherever its kernels support the shapes.
- **An explicit request runs or fails loudly.** A named model, profile, quant,
  backend or feature either runs or raises an error naming the missing
  capability. Silent downgrade (for example a named profile resolving to
  `strict`) is a defect.
- **A gate nothing can clear is a bug.** If you add a restriction, name the
  command that lifts it. If you cannot, do not add it.
- **Validate the space, not the gate point.** Test both sides of a threshold
  and one value unrelated to it.
- **Works in the harness is not works.** Exercise the change through
  `hipengine.LLM.generate()` or `hipengine serve` and confirm the intended route
  ran (selected variant, fallback reason).

## Quality and speed

- Production quality is judged by the operator gate (kernel vs float64
  reference, within its precision class) and the model-quality gate (gold-text
  NLL and task battery, or the relevant non-text outcome). `strict` is a debugging and bisection oracle, not the
  bar. Across arithmetic variants, output identity, strict-relative KL and
  top-1 are diagnostics. Require output identity only for strict or explicitly
  exact comparisons. Keep same-schedule determinism and ownership checks. See
  [`docs/EXECUTION-PROFILES.md`](docs/EXECUTION-PROFILES.md) §4.
- Kernel work follows the loop in [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md):
  prioritize recoverable request time relative to cost and uncertainty. No
  minimum gain or fixed number of attempts limits investigation. Allow bounded
  multi-step experiments in isolation. Measure directly or use DUODISCOVER to
  check a replay before pruning. Check operator accuracy before ranking and
  confirm wins end to end on the intended public path.
- **Measured vs inferred.** When you state a number, say what measured it
  (command, host, model). Label projections as projections. That is the whole
  evidence rule for conversation and commit messages; published benchmark rows
  follow [`docs/BENCHMARK.md`](docs/BENCHMARK.md).

## Architectural invariants

These define what hipEngine is. Changing one is an architecture decision for the
lead, not a refactor.

- **Torch-free runtime.** No `import torch` in any module reached by
  `hipengine.LLM.generate()`. Torch lives behind the optional `hipengine[torch]`
  extra as a dlpack bridge only.
- **Four-axis plugin registry.** Kernels are keyed by
  `(backend, layer, quant, variant)`. Never add `if backend == ...` or
  `if quant == ...` branches in dispatch, engine or model code; register a key.
  Specialize by supported shapes, layout and hardware capabilities in the
  registered implementation or its plan owner.
- **Fused kernels keep an unfused fallback** registered under their primitives.
- **Kernel bodies take raw device pointers**, never framework tensors. Only host
  launch wrappers convert.
- **`KVLiveSpans` is the attention ABI.** Paged-KV write and attention kernels
  read `(base_offsets, live_counts, token_positions, evict_mask)`. Do not
  shortcut to `(block_table, context_len)`.
- **Backends are peers:** `hipengine/kernels/hip_gfx1100/`, `hip_gfx1151/`,
  `cuda_sm86/`, `cpu_reference/`.

## Keeping changes local

- **Who owns the decision or state?** Change that owner. Consumers should
  use its result, not reconstruct it. Keep what was requested, what was
  admitted and what ran distinct.
- **Who else depends on it?** Check sibling paths and hand-written copies,
  keys and checkpoints when a shared contract changes. Prefer preserving
  fields by default with explicit exceptions. Use `scripts/code_graph.py`
  to find leads when useful; it is not a gate.
- **What if work stops halfway?** Identify who owns each handoff through
  publication and cleanup. Test competing users of shared state and failure
  around the handoff. Confirm the test exercised the intended path. Never
  resume from state whose integrity is uncertain.

## Working

- `git status -sb` first. Leave unrelated changes alone: other agents or the
  lead own them.
- Keep each change to one logical unit. Write or update the targeted test first
  when behavior or math changes.
- **Flags are a cost.** Prefer none. A flag that must exist defaults to the
  production behavior and gets a [`docs/REFACTOR.md`](docs/REFACTOR.md) entry
  naming its removal condition. Delete experiment toggles when the experiment
  is decided.
- GPU tests carry a HIP-availability guard so CPU-only CI skips them.
- Run the narrowest validation tier ([`docs/TESTING.md`](docs/TESTING.md) §6).
  State the reason and expected duration before anything over five minutes,
  then proceed: an assigned task is standing approval for its in-scope
  validation.
- **Commit immediately** when a unit is complete and validated. Do not wait to
  be asked.
- **Worklog entries** (`python3 scripts/worklog.py new`, committed with the
  unit) are for decisions, blockers, handoffs, and substantial landed units the
  next session needs. Record routine experiment outcomes in one
  [experiment file](benchmarks/experiments/README.md) per mechanism or sweep
  instead. Committed worklog entries are immutable.
- Docs under `docs/` carry front-matter (`status:` and `owns:`). After adding
  or moving one, run `python3 scripts/docs/check_docs.py --write`, then
  `python3 scripts/docs/check_all.py`. No hard-coded home directories in docs:
  use `~/` or repo-relative paths.
- Reserve [deep audits](audit/README.md#periodic-ownership-review) for
  lead-requested reviews. `audit/` and perflint stay off by default. Do not
  run, extend or satisfy them unless the lead asks.

## README

The root `README.md` is a lead-reviewed public product page. Edit only on
specific lead request or within Rule 0's fixed scope for an assigned release
or published benchmark rollup (release line or existing generated cells). Read
[`docs/HOWTO-README.md`](docs/HOWTO-README.md) in full, touch only the
requested lines, run its self-check, and run
`python3 scripts/sync_benchmark_readme.py --check` and
`uv run pytest tests/test_integration_benchmark_readme_sync.py`.

## Git

- **Never** `git add .`, `git add -A` or `git commit -a`. Stage explicit paths.
- Before committing: `git status -sb`, `git diff --staged --name-only`,
  `git diff --staged`.
- **Never** revert, restore, reset, clean or bulk-reformat files you did not
  change for this task unless the lead asks.
- Commit messages: `type: imperative summary (<= 72 chars)`, then bullets for
  non-obvious context, porting source (`nano-vllm-amd@f3a1c2e`) and evidence.
  Types: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `perf`, `port`,
  `kernel`.
- **No bylines:** no `Co-authored-by`, no agent attribution, no generated-by
  footers, no session URLs. Install the local guard once per clone with
  `python3 scripts/install_commit_msg_hook.py`. Git does not clone hooks;
  `python3 scripts/check_commit_msg.py <message-file>` also works directly.
- **Rebased hashes:** run `python3 scripts/commit_refs.py install-hooks` once per
  clone. After a rebase or amend it updates the hashes that benchmarks and docs
  cite. Commit those edits before you push.
- Never commit model weights, compiled `.so`/JIT caches, profiler dumps, raw
  logs, secrets, agent-runner folders (`.claude/`, `.codex/`, `.pi/`,
  `.multiloop/`) or vendored upstream repos.
- Coordinate when another writer is working on the same file, especially
  `AGENTS.md`, `docs/PLAN.md`, kernel/model registries or `hipengine/core/*`.
  Single-owner edits proceed normally.

## External reference repos

Read-only, under `~/`: `amd-gpu-tuning/` (kernel lineage),
`amd-gpu-tuning/nano-vllm-amd/`, `gufo-src/` (MIT; ports approved for the Qwen
lanes), `FastDMS/`, `FastKMS/`, `kvcache-quantization-research/`. Do not edit
them. When porting, cite source file and commit in the commit message.

## Communication

Lead with the result. Distinguish measured from inferred. If work is in
progress, say what the current result is or that there is none yet. A missing
benchmark is not a defect, and an ungated path is not a risk: report what ran,
what it did, and what is broken.
