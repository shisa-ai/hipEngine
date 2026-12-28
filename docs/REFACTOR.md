---
status: current
owns: Cleanup ledger for dead flags, duplicate dispatch paths, and fallback code to remove after optimal paths are proven.
---
# Refactor backlog

Only unfinished work belongs here. Remove an entry when its action or decision
is complete; keep implementation history and measurements in worklogs and Git.
An entry is not necessarily blocked: local design and implementation can start
before model-backed or hardware-specific completion checks. Reviewed against the
code and the local models on 2026-12-28; before calling a checkpoint missing,
look in `/models/gguf` and `/models/hf` as well as the Hugging Face cache.
Every entry names its owning repository path, concrete scope and completion
condition. `python3 scripts/docs/check_refactor.py` checks these fields, active
IDs, closed statuses and local links; it also runs in the documentation gate.
Preserve supported fallback paths and apply the verification rules in
[AGENTS.md](../AGENTS.md) and [EXECUTION-PROFILES.md](EXECUTION-PROFILES.md).

Scripts under `scripts/` are retained by default (lead decision, 2026-11-08). Retire one
only through a specific proposal that names the path, its current callers and doc
references, and its replacement command or why none is needed. Do not delete scripts in
unnamed batches.

## Outstanding work

### R0537 — Keep chat permission controls explicit

Owner: `hipengine/chat_cli.py`.

Scope: `--no-tools` and `--yes` control whether a model can run local Bash
commands. They are user permissions, not inference tuning switches.

Done when: remove these options only if local execution is removed or replaced
by equivalent startup permissions. Verify interactive consent, revocation and
piped input with `uv run pytest tests/test_unit_chat_bash.py`.

### R0535 — Retire the NemoChonk packed-trunk rollback lever

Owner: `hipengine/runtime/nemochonk_device.py`.

Scope: `resolve_lowp_trunk_enabled`, `NemochonkDeviceWeights.use_lowp_trunk`,
`_maybe_quantize_bf16`, `_lowp_trunk_bits`, `_gemm_bf16` and the
`HIPENGINE_NEMOCHONK_LOWP_TRUNK` rollback lever. The production path packs the
NemoChonk dense trunk into G32 Q4/Q5/Q6 at load time, with the W8/BF16 trunk
kept as the fallback for unsupported shapes and as the explicit rollback arm.

Done when: a second quality-gate and task-battery pass confirms the packed
trunk against strict and no profile or gate selects the W8 trunk, or the packed
trunk is rejected and removed with the W8 trunk restored as the only path.
Remove the env selector together with the W8-only trunk loader. Validation:
`scripts/nemochonk_quality_gate.py --model <snapshot> --repeats 1
--max-sequence-length 20480`, the committed 18-prompt task battery, and the
gfx1151 `scripts/nemochonk_bench.py` AR/MTP parity run.

### R0536 — Retire the NemoChonk packed-draft-head rollback lever

Owner: `hipengine/generation/nemochonk.py`.

Scope: `resolve_lowp_draft_head_bits`, `_ensure_mtp_runner`,
`ensure_lowp_lm_head` and the `HIPENGINE_NEMOCHONK_LOWP_DRAFT_HEAD` rollback
lever. The production path uses a packed G32 Q4 draft LM head for MTP; the
target verifier keeps the exact target head, so only MTP proposal cost and
acceptance change.

Done when: the packed draft head is the only draft head selected by the
production profile and the W8 draft-head copy is deleted, or the packed head
is rejected and the W8 copy is restored. Validation: the gfx1151
`scripts/nemochonk_bench.py --mtp-depths 1,2,3 --mtp-adaptive` AR/MTP token
parity run and the resident capacity-8 MTP parity tests.

### R0534 — Remove the campaign output comparison switches

Owner: `scripts/qwen4exp_halo_box_campaign_ab.py`.

Scope: `--allow-cross-mode-drift` and `--require-exact-output`.

Done when: each `--route-package` says whether it must match exactly, and both switches are gone.
Keep the exact-match test in `tests/test_unit_qwen4exp_halo_box_campaign_ab.py`.

### R0529 — Plan Hy4 prompt experts on the device

Owner: `hipengine/runtime/hy4_device.py`.

Scope: `hipengine/runtime/hy4_device.py` (`_feedforward`, `_experts_g128`, `_stage_routes`),
`hipengine/kernels/hip_gfx1151/hy4_glue.hip`.

Chunks of one to three rows with the INT4 group-128 weights of Hy4.1 already plan their experts on
the device (`29e490a04`). Larger chunks, and the GGUF weights, still read the routes back to the
host once per mixture layer. For Hy4.1 the device works on the shared experts meanwhile.

Done when: larger chunks need no host read of the routes, or a profile shows that the read costs
less than 2% of a prompt and this entry is deleted. Greedy tokens of a 512-token prompt match the
host session at the tolerance in `tests/test_gpu_hy4_device.py`.

### R0273 — Validate Laguna's public routes on gfx1151

Owner: `scripts/laguna_public_correctness.py`.

Scope: `hipengine/runtime/laguna_gguf_runner.py`, `hipengine/runtime/laguna_moe.py`,
`hipengine/kernels/hip_gfx1151/policy_laguna.py`.

Replaces the per-route public checks of R0259, R0265–R0267, R0269–R0271, R0274–R0276,
R0281 (ATTN, D12, Q5META, MIXED, Q4HEAD, IQ3, SPLIT, FUSION, IQ2), R0319, R0321, R0323, R0329,
R0331, R0333–R0336, R0338–R0341, R0343–R0351, R0367, R0368 and RF-8. Their code and primitive tests are
done; their full text is in this file's Git history. What none of them has is one run with real
weights that shows which kernels ran.

The loader accepts the older upload, `/models/gguf/laguna-s-2.1-e08e1fe855/laguna-s-2.1-Q4_K_M.gguf`.
Run this with the Laguna pass in [TODO.md](../TODO.md), which changes the loader for the current
file. The script's longest case has 213 tokens, so it does not reach the long-prompt routes: add
longer cases first.

Done when: `python scripts/laguna_public_correctness.py <model> --backend hip_gfx1151 --max-tokens 8
--output <out>.json` passes at 128, 512, 4,096 and one unrelated prompt length, with a partial
last chunk, a wrapped sliding window and a continued conversation; it records the selected
attention, output, router, expert and head variants, and memory returns to its starting count. The
retired `HIPENGINE_GGUF_Q4_K_DENSE_WMMA_TILE` and `HIPENGINE_GGUF_Q6_K_DENSE_WMMA_TILE` inputs
change nothing.

### R0249/R0250 — Validate Laguna's public routes on gfx1100

Owner: `scripts/laguna_public_correctness.py`.

Scope: `hipengine/kernels/hip_gfx1100/__init__.py`, `hipengine/runtime/laguna_gguf_runner.py`.

Replaces R0248 and the gfx1100 half of R0281-D12, R0281-Q5META and R0281-MIXED. The 75 GB `Q4_K_M`
file does not fit on a W7900. Use `Laguna-S-2.1-UD-Q2_K_XL.gguf`, which is not on the gfx1151 host.

Done when: the R0273 run passes with `--backend hip_gfx1100`, with a prompt long enough for the
ordered-F32 activation owner and the resident Q5 cache. The Q5 output and query/gate variants are
recorded, and the removed H7Y route is neither selected nor allocated.

### R0281-DFLASH — Laguna DFlash output differs from plain decoding

Owner: `hipengine/generation/laguna_dflash.py`.

Scope: `hipengine/runtime/laguna_moe.py`, `scripts/laguna_dflash_category_bench.py`,
`iq3_selected_down_tile`.

A recorded failure, not cleanup. The gfx1151 run
`benchmarks/results/2026-08-20-gfx1151-laguna-dflash-iq3-tile4-rejected.json` has the same
mismatches against plain decoding with tile 1 and tile 4, so the output tile is not the cause.
Nobody has repeated it on current code. The target (see R0273) and the drafter
(`/models/hf/laguna-s-2.1-dflash`) are on the gfx1151 host.

Done when: `python scripts/laguna_dflash_category_bench.py <model> <drafter> --backend hip_gfx1151
--direct-gguf --iq3-selected-down-tile 1 --output <out>.json` shows either no mismatch, or only
differences explained by batched rounding as in [EXECUTION-PROFILES.md](EXECUTION-PROFILES.md).
Otherwise trace the first differing verify, prefill or commit state and fix it. Then run blocking
and streaming DFlash through the public route, with continuation, cancellation and cleanup.
Keep the gfx1100 tile route and its tile 1 fallback.

### R0313–R0316 / R0318 / R0320 — Remove Laguna's old comparison modes and selectors

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `hipengine/runtime/laguna_moe.py`, `hipengine/runtime/laguna_gguf_runner.py`,
`hipengine/runtime/f16_weight_linear.py`,
`hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_q8_1_selected_prefill.py`.

Replaces R0258, R0264, R0322, R0324–R0328, R0330 and R0353, and the leftover inputs of R0321 and
R0340. Still in the code:

- Six mode names: `mmq128x32_d8_f32_rowvec`, `mmq64x32_d4_f32_rowvec`,
  `mmq128x32_d8_f32_wavecols`, `mmq64x32_d4_f32_wavecols_q4`,
  `mmq64x32_d4_f32_wavecols_direct_q4`, `mmq128x32_d8_f32_wavecols_direct_doublebuf`.
- Q6 layout and activation controls: `q6_qmicro`, `q6_qmicro_planar`, `q6_qmicro_permute`,
  `q6_compact_activation`, `q6_half_row_activation`, `q6_skip_padded_activation`, `integer_wmma`,
  `wmma_hoist_activation`.
- Diagnostic-only builds of the sliding-window value tail.
- The per-field cached-attention constructor inputs that `LagunaCachedPrefillPolicy` replaces, and
  `HIPENGINE_LAGUNA_F16_DECODE`, which `f16_decode_strategy(...)` replaces.

**Decision needed:** keep or delete two diagnostic families, the older gfx1100 grouped-IQ variants
(R0258) and full-score long attention (R0264). `prefill_long_attention_hipblaslt` also turns on
the bounded production route, so deleting it as if it only controlled full-score breaks long
prompts. In the IQ maps, removing an interface entry alone can call a kernel with the wrong
operands: remove registration, body, mapping and test together.

Done when: each name above is gone, or has a named script that still needs it and passes it
explicitly. Keep the reference kernels that GPU tests compare against, the cache conversion for
older layouts and the IQ primitives that Qwen GGUF shares. Run the selected-MMQ, runner, layout and
full expert-layer GPU tests, then R0273's run with unchanged routes and output.

### R0354 / RF-9 — Laguna structure: paired expert cache and attention file split

Owner: `hipengine/loading/laguna_gguf_materialize.py`.

Scope: `hipengine/loading/laguna_gguf_materialize.py`,
`hipengine/kernels/hip_gfx1100/attention/laguna_kv.py`.

Two independent pieces of work:

- **Paired expert cache (R0354).** The `laguna-repacked-v1` cache stores the two Q4 expert matrices
  separately, and every load interleaves them. Add a versioned paired payload that replaces both.
  Move the scripts that read the old entries before removing
  `use_q4_expert_t16_dual_interleaved=False` and `--ordinary-q4-expert-t16`.
- **Attention file split (RF-9).** Give KV write, global attention, sliding-window attention and
  test-only kernels their own source files. List every exported symbol, registration, caller and
  test first: a body without a Python wrapper may still be a helper or a test control. Keep names,
  raw-pointer and `KVLiveSpans` ABIs, registry keys and build-cache keys.

Done when: both cache versions and raw or partial sources load with the same bytes, and the split
changes no kernel name, default or arithmetic. R0273's run passes after each.

### R0177 / R0292 — Public planar-Q6 chunk-policy validation

Owner: `hipengine/runtime/qwen35_gguf_runner.py`.

Scope: `_small_b_rowtile_chunks`.

The gfx1100 defaults-only direct and HTTP checks are complete. Both exercised the
planar Q6 root at eight requests and a non-divisible packed width; outputs matched
the registered four-row composition and allocations returned to baseline. The
same width-eight Japanese translation case disagreed with autoregressive decode
under both chunk policies. That came from the packed planar-Q6 prefill projection and is
[repaired](../worklog/entries/20261121T032539.131734Z-lhl-r0509-packed-q6-prefill-2ccb11.md). See the
[gfx1100 validation record](../worklog/entries/20261120T192048.812558Z-lhl-gfx1100-planar-q6-chunks-d4b9e8.md).

Done when: exercise `LLM.generate()` and `hipengine serve` on gfx1151 with default
policy. Trace Q6 root chunks at eight requests and a non-divisible packed width,
and compare logits/output and cleanup with the registered four-row composition.

### R0213 — Mirrored INT8 fallback migration and validation

Owner: `hipengine/kvcache/dense.py`.

Scope: `tests/test_unit_qwen38_int8_kv_capability.py`; `tests/test_unit_qwen35_gguf_int8_kv_policy.py`; `tests/test_unit_gguf_packed_verify_layout.py`.

The gfx1100 public lifecycle check passed on Qwen3.8-27B-Q4_K_M with compact
INT8 and a diagnostic mirror control. `LLM.generate_detailed()` reported
`int8_direct` without persistent mirrors and `bf16_mirror` with real mirror
allocations. Short ragged prompts, a 1153-token prompt and a shifted continuation
with 512 reused tokens produced matching greedy IDs. Both arms passed
cancellation, refill, named capacity refusal, recovery and allocation teardown.
The capability, policy, packed layout and INT8 MTP host bundle and four live
page/split transition cases passed.

Done when: validate the corresponding public lifecycle on gfx1151, then migrate
or explicitly retire the remaining shared mirror consumers before removing their
allocation, copy and attention dispatch code. The scratch planner, resumed
prefill, packed verifier state transfer and full-attention cache binding still
consume mirror state; the gfx1100 comparison does not retire any of them.

### R0214/R0215 / R0378 — Cumulative-semantic rollback-control migration

Owner: `hipengine/kernels/hip_gfx1100/__init__.py`.

Scope: `scripts/qwen35_08b_cumulative_semantic.py`; `HIPENGINE_GGUF_Q8_T16_DUAL_WMMA_PREFILL`,
`HIPENGINE_GGUF_DENSE_WMMA_RESIDUAL`; `HIPENGINE_GGUF_DENSE_WMMA_BULK`.

Done when: validate the actual Qwen3.5-0.8B Q4_K_M and Q8_0 callers on gfx1151.
Both checkpoints are now present in the local `/models/gguf` catalogue (added
2026-11-09, valid GGUF v3), so the artifact dependency is resolved. The clearing
is gfx1151-only: the dense-WMMA bulk (`GGUF_DENSE_BF16_WMMA_BULK_PREFILL`) and the
narrow rows512/K1024/N16+N16 Q8-T16 pair (`GGUF_Q8_T16_DUAL_WMMA_PREFILL_SHAPES =
{(512, 1024, 16, 16)}`) are declared only in `hipengine/kernels/hip_gfx1151/policy_gguf.py`; gfx1100
declares neither, and the cumulative harness is bound to `hip_gfx1151`. Deferred
to the gfx1151 machine; other available Qwen models do not establish engagement of
the narrow pair.
The diagnostic-control migration is implemented: the cumulative harness uses
`cumulative_prefill_diagnostic`, threshold children carry explicit scoped arguments,
and production no longer reads these three environment controls. Dispatch tests
cover bulk policy at 511/512/513 and unrelated lengths; defaults and primitive
fallbacks are unchanged. **Clearing action:** on a gfx1151 host with those checkpoints (now available),
exercise public p512 generation and eager/graph decode, trace pair/residual
selection, compare against registered scalar/singleton/add controls, and verify
cleanup. See the cumulative-prefill worklog entries for migration evidence.
This remaining backend dependency does not restrict runtime admission.

### R0523 — DSpine drafter Q8_0 quantization rollback control

Owner: `hipengine/runtime/dspine.py`.

Scope: `HIPENGINE_DSPINE_DRAFTER_Q8` (default on); the BF16 fallback branch in
`DFlash2NativeDrafter._dense_proj` and the per-layer Q8_0 tile upload in
`DSpineNativeDrafter.__init__`.

The DSpine forward is bandwidth-bound; quantizing gate/up/down/o to Q8_0 T16
tiles and running the row-tiled Q8 WMMA prefill cuts the forward 44.8->17.4 ms
(2.57x) and the matched full-mtpbench decode 12.43->14.05 tok/s (+13%), AR-exact,
acceptance preserved (0.513->0.520). v_proj stays BF16 (the Q8 kernel is slower
at out_features=1024). The control defaults on (production behavior) and exists
only as a drafter-precision rollback lever.

Done when: the Q8 drafter path is the validated default across admitted DSpine
configurations and a precision rollback is no longer required, or the control is
folded into a general drafter-quantization setting if extended to DFlash2/EAGLE.
**Clearing action:** run `scripts/qwen38_dspine_baseline.py --candidate-budget 5
--gpu-refine --reps 3 --max-new-tokens 25` with the control unset, confirm
AR-exact output and acceptance, then remove the env read and the BF16 fallback
branch.

### R0524 — DFlash2 drafter Q8_0 quantization rollback control

Owner: `hipengine/speculative/dflash2_native.py`.

Scope: `HIPENGINE_DFLASH2_DRAFTER_Q8` (default on); the BF16 fallback branch in
`DFlash2NativeDrafter._dense_proj` and the per-layer Q4_K and Q8_0 tile uploads
in `DFlash2NativeDrafter.__init__`. Since 2026-12-23 gate/up/down are Q4_K where
the row-tiled kernels take the block; the same control reverts them.

Companion to R0523 (DSpine). Quantizing gate/up/down/o to Q8_0 T16 tiles and
running the row-tiled Q8 WMMA prefill lifts the matched full-mtpbench DFlash2 B3
decode 9.89->10.83 tok/s (+9.5%), AR-exact, acceptance unchanged (2.319). v and
the conv projections stay BF16 (Q8 is slower at small out_features). The control
defaults on (production behavior) and exists only as a drafter-precision
rollback lever.

Done when: the Q8 drafter path is the validated default across admitted DFlash2
configurations and a precision rollback is no longer required, or the control is
folded into a general drafter-quantization setting.
**Clearing action:** run `scripts/qwen38_dflash2_baseline.py --block-size 3
--reps 3 --max-new-tokens 25` with the control unset, confirm AR-exact output and
acceptance, then remove the env read and the BF16 fallback branch.

### R0525 — EAGLE-4 drafter Q8_0 quantization rollback control

Owner: `hipengine/runtime/eagle4.py`.

Scope: `HIPENGINE_EAGLE4_DRAFTER_Q8` (default on); the BF16 fallback branch in
`DFlash2NativeDrafter._dense_proj` and the Q8_0 tile upload in
`EAGLE4NativeDrafter.__init__`.

Companion to R0523/R0524. Quantizing the bf16 FFN/attention projections (gate/
up/down/o/v) + fc to Q8_0 T16 tiles cuts the device-resident draft chain (n2)
13.23->8.46 ms (1.56x) and the matched full-mtpbench EAGLE-4 n2 decode
16.33->17.99 tok/s (+10.2%), AR-exact, acceptance unchanged (0.650). q/k and the
full-V efficient head stay f32/BF16; the small efficient-head down_proj (out=128)
stays BF16. The control defaults on (production behavior) and exists only as a
drafter-precision rollback lever.

Done when: the Q8 drafter path is the validated default across admitted EAGLE-4
configurations and a precision rollback is no longer required, or the control is
folded into a general drafter-quantization setting.
**Clearing action:** run `scripts/qwen38_eagle4_baseline.py --n-draft 2 --reps 3
--max-new-tokens 25` with the control unset, confirm AR-exact output and
acceptance, then remove the env read and the BF16 fallback branch.

### R0530 — Buffered MoE NextN prompt priming

Owner: `hipengine/runtime/qwen35_gguf_nextn.py`.

Scope: `_bulk_prompt_prime`, `_prime_prompt_rows_bulk` and
`Qwen35GGUFResidentSession.prime_hidden_sequence_kv`.

A multi-request MoE NextN executor buffers every prompt hidden row up to the full
context and appends the K/V at prefill end through the packed verify workspace.
Every other executor appends bounded runs of 256 rows while the target prefills
(`_append_prompt_kv_rows`), which needs no context-sized buffer. The append never
runs the draft FFN, so MoE needs no separate path.

Done when: a multi-request run of a GGUF MoE NextN model on gfx1100 gives the same draft counts and outputs with `_bulk_prompt_prime` false.

### R0526 — GGUF direct INT8 prefill rollback control

Owner: `hipengine/runtime/qwen35_gguf_runner.py`.

Scope: `HIPENGINE_GGUF_INT8_PREFILL_DIRECT` (default on); the BF16-oracle
prefill attention branch it selects when set to `0` on mirror-free INT8 KV.

Direct prefill reads the retained INT8 store instead of a temporary BF16 K/V
oracle. The calibrated same-prefix evaluator and the six-category task gate
accepted it for per-token-head and tail-four Hadamard INT8 on Qwen3.8-27B
(gfx1100), and it is the default. The control exists only as an arithmetic
rollback lever.

Done when: the direct route has served the admitted mirror-free INT8
configurations as the default without a rollback, including a gfx1151 run.
**Clearing action:** run
`python scripts/execution_profile_gguf_int8_direct_prefill_task_gate.py --model "$GGUF_MODEL" --backend <target>`
(both `--kv-layout` values)
on each target with the control unset and confirm the candidate arm passes,
then remove the env read and the oracle branch selected by `0`.

### R0217 — PM4 diagnostic controls and transport rollback

Owner: `scripts/pm4_graph_bench.py`.

Scope: `pm4_stateful`, `pm4_timestamps`, `HIPENGINE_SUBMISSION_TRANSPORT`.

The comparison interfaces have live owners: `scripts/pm4_graph_bench.py` owns
explicit global-dependency (`pm4_stateful`) and timestamp (`pm4_timestamps`)
comparisons in separate submission contexts; `scripts/pm4_lifecycle_repro.py`
owns timestamp/quarantine stress controls. `pm4_stateful_local` is already
rejected: canonical `pm4` uses stateful registers with local dependencies.
The transport selector remains the supported explicit rollback interface in
`hipengine/core/pm4/transport.py`; do not delete these distinct comparisons as
unused aliases. Muse Glimmer on gfx1151 also needs HIP graphs as the strict
reference, for short initial requests, and when native graph inspection rejects
a capture. Keep the `hipgraph` rollback until the native path covers these
cases and another independent reference can isolate submission regressions.

Done when: resolve the recorded ROCm/ROCm#6529 lifecycle investigation on
gfx1100 and validate public automatic/explicit transport, rebuild, cancellation,
shutdown and resource cleanup. **Safe device checks now run and pass on the W7900
host** (HIP 7.15.0): the runbook §2 safe no-submit control ends
`completed_without_issue_6529_signature` (8/8 cycles, clean teardown, no
devcoredump), and the safe submit+reuse arm is clean for hipgraph/aql/pm4 (4/4
each); see
[`worklog/entries/20261111T004927.107320Z-lhl-r0217-pm4-safe-lifecycle-bffeed.md`](../worklog/entries/20261111T004927.107320Z-lhl-r0217-pm4-safe-lifecycle-bffeed.md)
and `benchmarks/results/2026-11-11-gfx1100-pm4-r0217-safe-lifecycle.json`.
**Remaining blocker:** resolving #6529 needs the destructive submit/recreate
discriminator, which requires separate explicit operator approval (idle isolated
GPU, card may reset). **Clearing action:** run that approved destructive arm per
`docs/reference/PM4.md`'s issue-grade runbook; the safe public transport lifecycle
checks are already done.
The local graph-bench/transport/lifecycle unit bundle passes (40 tests); it does not prove
gfx1100 device behavior. Preserve HIP graph and distinct AQL profiling, and keep
full provenance serialization out of replay.

### R0219 — Decide source-F16 prefill on gfx1100

Owner: `hipengine/runtime/qwen35_gguf_runner.py`.

Scope: `q6_f16_*`, `use_t16_f16_rocblas_prefill=False`.

gfx1151 dropped this route on 2026-12-22: it made 512-row Qwen3.8-27B prefill calls three times
slower than the T16 kernels, with identical tokens and logprobs. Only gfx1100 still selects it.
Its correctness there is
[established](../worklog/entries/20261111T171418.114531Z-lhl-r0219-source-f16-gfx1100-6c7056.md);
its speed against the T16 kernels is not.

Done when: an A/B on a W7900 with the route on and off, at 512, 1,024 and 4,096 prompt tokens,
decides it. If it is not faster, delete the route, its policies and the constructor opt-out.
Otherwise keep it and close this entry with the numbers.

### R0231 — Maple CUDA resident fixed-batch owner

Owner: `hipengine/generation/maple.py`.

Scope: `MapleCudaRunner.prefill_native()`.

Done when: Dependency: a CUDA resident-batch owner is not implemented. The CUDA package already provides
per-request batched QK/KV-write and attention leaves, but `MapleBatchRunner` constructs HIP buffers
and libraries, and the CUDA factory disables that resident owner. Do not flip the factory boolean or
route CUDA through HIP builders to bypass the missing implementation. **Clearing action:** implement
a CUDA owner with independent per-request span/KV arenas and CUDA libraries, wire existing batched
leaves and row-reuse head execution, and enable it through the public factory. Validate sparse
c2/c4/c8 admission, cancellation/reclaim, staggered refill, singleton-in-c8, full natural/heldout
trajectories and cleanup. On CUDA hardware run `HIPENGINE_RUN_CUDA_MAPLE=1 python -m pytest
tests/test_gpu_cuda_sm120a_maple.py -q`, then `python scripts/maple_public_batch_bench.py --backend
cuda_sm120a --out /tmp/maple-cuda-public-batch.json`. Extend those gates to cover the new owner
rather than counting serialized c1 calls as batching. This is implementation work, not a
missing-evidence gate; working c1 execution and its oracle remain unchanged.

### R0281-PARO-ARGRAPH — gfx1151 greedy graph mismatch

Owner: `hipengine/runtime/qwen35_paro_runner.py`.

Scope: `capture_decode_graph()`.

Done when: Remaining work: trace and repair the first graph/eager state or arithmetic difference before
removing the gfx1151 eager policy. Keep the working eager route, gfx1100 graph route and explicit
diagnostic capture; absence of a measurement on another architecture is not itself a capability
failure. **Clearing action:** run an eager/graph/eager control with identical inputs, then compare hidden,
Conv/GDN and live KV at each transition with identical inputs. Extend the repair gate to long
replay, reset/reuse, cancellation and shutdown. The fixture CLI in
`scripts/qwen35_decode_graph_fixture_gate.py` compares generated IDs and final logits, not all
persistent state; it also labels its backend statically, so verify the runner's resolved backend
rather than trusting that field. Run the graph-policy nodes in
`tests/test_unit_generation_qwen35_paro.py` and `tests/test_unit_qwen35_resident_batch_layout.py`,
then exercise public `LLM.generate()` with the repaired route confirmed and allocations drained.
Evaluate capture-inclusive wall separately before an automatic performance choice.

### R0281-SELECTED-PAIR — Selected-MoE pair-reuse control retirement

Owner: `hipengine/runtime/qwen35_gguf_runner.py`.

Scope: `HIPENGINE_GGUF_T16_SELECTED_PAIRREUSE`, `HIPENGINE_GGUF_T16_SELECTED_DOWN_PAIRREUSE`,
`HIPENGINE_GGUF_T16_SELECTED_Q6_DOWN_PAIRREUSE`.

Done when: migrate all on/off diagnostic callers to explicit scoped policy before removing
the compatibility environment readers. `selected_pair_diagnostic(pair=..., down=...,
q6_down=...)` overrides selection within one context; an unspecified field uses its
request-local package floor. The batch-route gate now uses that scope without modifying
these environment values and reports scoped policy separately from ambient metadata.
Preserve per-lane fallback kernels, backend defaults and the separate request-local
small-row scope.
The packed-width scopes are context-local. On the W7900, public production generation
on Qwen3.6-35B-A3B-UD-Q4_K_M at request widths 3, 7, 8 and 9 matched greedy tokens
with package defaults, forced on and forced off, and returned tracked allocations to
baseline. Direct callable tracing confirmed Q4 gate/up at physical width eight and
Q6 down with the explicit opt-in. This model has no Q5_K down experts; the Q5_K leaf
passed primitive parity, but a public Q5_K trace needs a compatible checkpoint.

**Clearing action:** run `tests/test_unit_qwen35_gguf_compact_moe_gemv_routing.py`
and `tests/test_unit_execution_profile_gguf_batch_route_gate.py` with reader removal;
migrate the gate metadata and `docs/ENVS.md` together. Preserve the remaining
model-backed Q5_K check and the gfx1151 callable, neighbor-width, parity and cleanup
matrix before removing any shared reader.

### R0375/R0376 — gfx1151 pack8 comparison-control ownership

Owner: `hipengine/runtime/gguf_linear.py`.

Scope: `HIPENGINE_GGUF_Q4_PACK8_WMMA_BULK`, `HIPENGINE_GGUF_Q4_PACK8_DUAL_WMMA_SILU_PREFILL`.

**Decision needed:** migrate active cumulative/threshold/probe consumers to explicit diagnostic
policy before deleting either environment control. Keep tile8x8, singleton WMMA and unfused SiLU as
low-level numerical references. Do not change backend admission or arithmetic as a side effect of
retiring comparison controls; broader shape selection is a separate capability task.

Done when: run `uv run pytest tests/test_unit_qwen35_08b_threshold_environment.py
tests/test_unit_qwen35_08b_cumulative_semantic.py tests/test_unit_qwen35_08b_threshold_artifact.py
tests/test_unit_gguf_linear_dispatch.py`, then exercise the migrated policies through the cumulative
packet and public `LLM.generate()` on HIP. Check current/older-role engagement, single/paired/fused
dispatch, 511/512/513 and unrelated lengths, full logits/state, repeated role order and cleanup
before removing the env readers.

### R0459 — Decide the row-split GDN routes

Owner: `hipengine/generation/qwen4_exp_profiles.py`.

Scope: `qwen4exp_gdn_rowsplit_prefill`, `qwen4exp_gdn_rowsplit_decode`,
`qwen4exp_gdn_tiled16_multi_prefill`.

The multi-column route is the production owner on layers 27–47. The multi-column, row-split, DPP and
strict references stay registered. The check that was missing needed a Qwen4Exp `Q4_K_M` file; one is
now in `/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_M`.

Done when: that file loads with `hipengine.LLM(..., execution_profile="production")`, generates and
closes, and the GDN variant that ran is recorded. Then remove the row-split routes if neither
`UD-Q4_K_XL` nor `Q4_K_M` selects them.

### R0484 — Surya decode fallback and sparse-chunk work

Owner: `hipengine/runtime/surya.py`.

Scope: `surya_scatter_kv_f32_spans`, `tests/test_gpu_surya_kv_spans.py`.

Current: the runtime fallback is now a span-aware, separate QK/softmax/AV chain
for arbitrary positive head widths and divisible GQA ratios. The dense rocBLAS
chain remains only a diagnostic oracle. Nonidentity pages, eviction, causal and
partial contexts, empty visible sets and masked NaN payloads pass on gfx1151;
see `worklog/entries/20261106T010248.235022Z-lhl-r0484-span-fallback-cfe822.md`.
Public continuation has not been run; device fixtures do not show it.
The checkpoint is in `/models/gguf/surya-ocr-2` on the gfx1151 host. The Surya scripts look only
in the Hugging Face cache, so link it there first
(`models--datalab-to--surya-ocr-2/snapshots/<name>`).

**Remaining contract validation:** exercise public Surya generation and continuation
with the span-aware fallback before retiring the dense diagnostic oracle.

Done when: Deferred optimization follow-up: profile sparse live spans before changing the fused producer's
full-chunk dot products. Bounding work by visibility must preserve token positions and masking;
verify with the spans GPU suite and the applicable numerical gate.

### R0488 — Surya same-process comparison failure

Owner: `scripts/surya_perf_compare.py`.

Scope: `scripts/surya_perf_compare.py --merge`, `lane_isolation`.

Done when: Link the checkpoint as described in R0484, then run
`python3 scripts/surya_perf_compare.py --split all --runs 3 --lanes hipengine_gpu,torch_cuda` in the
HIP environment. Compare with isolated runs, find and repair the first divergent state, and require
every combined row to pass before publishing a replacement comparison. Preserve historical artifact
provenance; remove any still-applicable scoreboard isolation caveat only when the new comparison no
longer needs it.

### R0490 — Explain the Surya vision tile-shape spikes

Owner: `scripts/surya_vision_tiling_cost.py`.

Scope: `SHAPE_TILE_*`.

Done when: Link the checkpoint as described in R0484 and use `rocprofv3` from the configured
ROCm environment. Compare kernel traces for the 128-row and
512-row shapes at 4096 patches, using `rocprofv3 --kernel-trace -- python3
scripts/surya_vision_tiling_cost.py --pages page_ja.png --blocks 128,512 --reps 3 --out
/tmp/surya-4096-shapes.json`. Attribute any shape-dependent latency to the actual kernels before
changing the policy; a rocBLAS selection change is still only a hypothesis. A policy change requires
the applicable numerical gate and public Surya validation.

### R0491 — Surya mid-size and A4 vision tile investigations

Owner: `scripts/surya_vision_tiling_cost.py`.

Scope: `scripts/surya_vision_tiling_cost.py` — Surya mid-size and A4 vision tile investigations.

**Experiments:** link the checkpoint as described in R0484 and run `python3
scripts/surya_vision_tiling_cost.py --pages page_dense.png,page_ja.png,page_long.png --blocks
64,96,128,192 --reps 3 --out /tmp/surya-midsize-shapes.json` and extend the probe to nearby mid-size
grids before choosing a new envelope. Do not special-case the lone historical mid-size anomaly.

Done when: For A4, separate a larger scratch budget from an envelope change: the byte budget is the limiting
policy. Start with `python3 scripts/surya_vision_tiling_cost.py --pages page_a4.png --blocks
2048,4096,8192 --reps 3 --out /tmp/surya-a4-shapes.json`. The dense A4 comparison remains unrun and
needs a separately resource-checked large allocation; shape-to-shape results do not establish dense
parity. Any policy change needs the applicable numerical gate and public Surya validation.

### R0492 — Bound Surya causal-prefill keys per tile

Owner: `hipengine/runtime/surya.py`.

Scope: `SuryaGpuRunner._attention_packed`.

Done when: Link the checkpoint as described in R0484, then use the configured ROCm
environment to profile with `rocprofv3 --kernel-trace -- python3
scripts/surya_gpu_rocprof_driver.py --phase prefill --repeat 3`. Use the driver phase markers to
exclude vision/load work. If score computation is worth optimizing, implement the bounded-key path
and compare against the current chain on dense, partial-tail and multi-tile prompts, then run the
applicable numerical gate and public Surya generation. Keep the current working implementation until
that replacement is ready.

### R0495 — Decide CPU-reference vision admission

Owner: `hipengine/generation/surya.py`.

Scope: `LLM.generate()`; `datalab-to/surya-ocr-2`.

Done when: Deferred policy decision: the CPU-reference generator has no vision resource ceiling. Choose a
configurable patch/memory budget or calibrate a CPU timing estimate before adding admission there.
GPU timing constants do not describe CPU execution. Preserve existing runnable inputs until that
policy is chosen; no arbitrary default ceiling is added by this cleanup. Validate the selected
policy on both sides of its limit and an unrelated size through `LLM.generate()`.
R0484 says where the checkpoint is.

### R0515 — Decide retirement of the Gemma 4 gate/up MMQ rollback

Owner: `hipengine/kernels/hip_gfx1100/gemma4/gemma4_experts.py`.

Scope: `HIPENGINE_GEMMA4_MOE_GATE_UP_MMQ`; `gemma4_project_experts_gate_up_mmq`.

**gfx1151 verdict recorded** (`worklog/entries/20261107T224344.938223Z-lhl-r0515-gfx1151-verdict-021ee8.md`): with the frozen
teacher-forced evaluator, the default route matches the `=0` fp32 grouped reference
exactly (KL 0, zero flips) on frozen and probe corpora from 16 to 2048 ids. A single
prefill forward is also bit-identical at 16-512 ids. But on the UD-Q4_K_XL artifact
the lever only engaged the exact Q5_K `gate_up_iu8` leaf; the Q4_K MMQ32 int8 leaf,
the one behind the recorded short-prefill divergence, declined in every run. The
verdict therefore does not cover MMQ32. **gfx1100 confirms (2026-11-08, W7900):**
`gemma4_mmq_default_route_check.py` on the same UD-Q4_K_XL artifact reports
`mmq_ran=False` with routes `selected_gemv`/`grouped_prefill`/`gate_up_iu8` and no
`gate_up_mmq32`, so the MMQ32 precondition is unmet on this artifact on both
backends; a Q4_K-expert artifact that actually routes MMQ32 is still required.

Done when: on a host and artifact where `gemma4_project_experts_gate_up_mmq` actually
serves Q4_K layers through MMQ32 (`gemma4_moe_expert_route_counts()` reports
`gate_up_mmq32`), run `scripts/gemma4_teacher_forced_gate.py` capture under
`HIPENGINE_GEMMA4_MOE_GATE_UP_MMQ=0` and gate the default at short (16-128), long
(>=1024) and probe-corpus lengths with distinct recorded routes. If it passes, remove
the lever and migrate its A/B callers (`scripts/gemma4_mmq_arm_attribution.py`,
`scripts/gemma4_mmq_prefill_length_probe.py`, `scripts/gemma4_mmq_default_route_check.py`,
the row-invariance GPU tests) to the exact `HIPENGINE_GEMMA4_MOE_PREFILL=grouped` pin.
This is switch retirement, not reconsideration of the default-on decision.

### R0521 — Revisit backend-specific decode graph engagement separately from telemetry

Owner: `hipengine/runtime/gemma4_decode_graph.py`.

Scope: `gemma4_decode_graph.py`, `_CAPTURE_MAX_KEYS`, `GEMMA4_DECODE_GRAPH_CAPTURE_MAX_KEYS`,
`launched_fallbacks`.

Done when: Deferred optimization decision: reduce capture/replay overhead or remeasure the crossover on
each affected physical host before changing its policy. Compare public decode with graph selection
confirmed, including capture amortization, short and long requests, and contexts on both sides of
the threshold. Preserve replay parity and request/resource lifetime checks.

Retire graph rollback and fallback telemetry separately only when no supported fallback or
diagnostic caller remains. Preserve backend independence; broader engagement on one host does not
establish another host’s crossover.

### R0003 — Choose a DMS layout that preserves interior-expiry semantics

Owner: `hipengine/kvcache/dms.py`.

Scope: `build_dms_live_mask`.

**Deferred design decision:** choose between a prefix-only head-advance fast path with interior
compaction, or a layout that separately represents retained history and the expiring window. The
latter requires coordinated attention-reader, allocator, snapshot, prefix-cache and speculative
rollback changes; neither may silently discard non-evictable history. Account for reserved extent
bounds and wrap/rebase behavior before changing `base_offsets`.

Done when: cover interior expiry, prefix expiry, no expiry, mixed heads, capacity boundaries
and repeated wrap/rebase against the host oracle. Run `tests/test_gpu_dms_append_decode_hip.py`,
INT8 device-payload, compact-attention, prefix and transaction tests, then public DMS generation
including continuation and rejected speculative suffixes. Profile the selected route before claiming
an append-cost improvement. Keep the existing race-safe staging until its data movement is replaced
safely.

### R0011 — Define bounded generic-provider child ownership

Owner: `hipengine/generation/engine_service.py`.

Scope: `generate_detailed`, `stream_detailed`.

**Implementation in place:** generic child admission, bounded advancement and retirement now
have an explicit contract independent of model-attached MTP. The submit/poll adapter advances
children on the service driver and contains per-child failures. Laguna DFlash uses private target
sessions, drafters and cycles, advancing one prompt token or one speculative cycle per tick.
Cancellation, deadlines, shutdown, partial setup failures and zero-token requests have focused
coverage. See `worklog/entries/20261106T075454.368851Z-lhl-r0011-laguna-children-d77b10.md`
and `worklog/entries/20261106T075838.544970Z-lhl-r0011-real-deadline-fdc5ae.md`.

**Remaining validation:** public LLM method tests inject the service with synthetic model work;
they do not exercise loader construction or actual inference. The Laguna
target and DFlash drafter are now on the gfx1151 host (see R0273 and R0281-DFLASH). Keep this
entry open until that public route and provider lifecycle packet run with those artifacts.
Do not execute model work on frontend threads or hide a whole generation in an administrative
command; preserve the service's sole-driver ownership.

Done when: extend `tests/test_integration_engine_service_speculative_ownership.py` with an
actual generic-only child adapter and test blocking/stream agreement, slow work beside another
request, cancellation, deadlines, provider errors, shutdown and subsequent recovery. Then exercise
generic-only generation through `LLM.generate()` or the server and confirm the intended provider and
driver ownership. Existing tests of rejection and MTP compatibility are containment coverage, not
proof that the missing generic lifecycle is implemented.

### R0131 — Coordinate live-derived Surya split planning with launch bounds

Owner: `hipengine/runtime/surya.py`.

Scope: `surya_full_attn_decode_f32_spans`, `spans.max_live_count`.

**Deferred arithmetic/launch design:** pass a validated live launch bound and consistent split count
through the wrapper, or provide storage for the actual capacity-derived count. The runtime now
passes its allocation plan's chunk and split capacity explicitly; the wrapper rejects undersized
partial buffers before submission. Host regressions cover allocation/launch agreement (see
`worklog/entries/20261105T212021.191426Z-lhl-r0131-workspace-943878.md`). Keep the physical
page/span bounds separate from the live work bound, and size all three partial buffers for the
launch they serve. Account for growing live counts, graph reuse and empty producer ranges.

Done when: add host launch/allocation regressions for unequal capacity and live counts,
including capacity/live-count mismatches and alignment boundaries. Run `tests/test_gpu_surya_kv_spans.py`, the
applicable production numerical gate and strict fallback checks, then public Surya continuation at
fixed live lengths across different configured capacities. Profile before claiming convergence or
speedup.

Do not apply a chunk-only override: capacity 5000 with chunk64 requires 79 partials, not the
live4096 plan’s 64. Cover that mismatch in regression tests. Retire capacity-derived chunking only
after wrapper counts and all partial-buffer allocations agree.

### R0132 — Bound native MTP verification by capacity on gfx1151

Owner: `hipengine/runtime/gguf_native_spec_cycle.py`.

Scope: `native_target_context_limit`; `GGUF_SPECDEC2_NATIVE_TARGET_CAPACITY_FFN_KINDS` in
`hipengine/kernels/hip_gfx1151/policy_gguf.py`.

gfx1100 declares `{"dense", "moe"}`, so the allocated session capacity is its only limit. gfx1151
declares nothing and keeps a fixed limit of 65,544 positions. By the code, a dense Qwen request
that ends beyond it verifies on the `serial_exact` path; this has not been measured.

Done when: gfx1151 declares both kinds, and the fixed limits on both backends are gone or apply only
to routes that need them. Run the native-context and native-cycle unit tests, the native-context
state and logit gate, and public MTP generation on both sides of 65,544 positions and at one
unrelated length, with the verify route recorded and rollback checked.

### R0139 — Replace file-type policy predicates with actual operand contracts

Owner: `hipengine/loading/qwen35_gguf_policy.py`.

Scope: `hipengine.loading.qwen35_gguf_policy`, `GGUF_FP16_RECURRENT_STATE_DEFAULT_FILE_TYPES`,
`GGUF_DENSE_Q4_QMICRO_T16_GATE_UP_FILE_TYPES`.

**Deferred policy migration:** inventory the stamp consumers in recurrent state, qmicro, NextN/GDN,
scratch/source-F16, Q6 and automatic MTP, then bind each to actual role/shape/type/layout and
execution-profile requirements. Separate kernel capability from arithmetic-default selection:
unfamiliar compatible artifacts must not require a benchmark record to execute. Do not use a
histogram or successful load as proof of an arithmetic contract. Preserve existing precision while
separating global IQ repack eligibility from F32 contraction.

Done when: test identical stamps with different maps, identical histograms with types
exchanged between sensitive roles, partial NextN plans and optional sidecars. Run shared-policy and
route-audit tests, then public loading/generation for compatible unseen tensor maps and explicit
incompatible requests. Any changed arithmetic default must pass its profile gate. Preserve
source-bound certificate consistency without turning source identity into measured-artifact
admission.

### RF-1 / R0187 — Finish owner-bound policy resolution using existing profile infrastructure

Owner: `hipengine/execution_profiles.py`.

Scope: `hipengine/execution_profiles.py`, `gguf_linear.py`.

**Deferred ownership design:** extend the existing plugin-owned construction boundary with typed
resolved decisions and explicit resource/shape-dependent plans. Identify which values belong to a
model, session or request and which must vary with live shape. Parse user environment input at
adapters, not in hot methods; preserve explicit scoped diagnostics without ambient-state leakage.
R0149 owns the remaining concrete Qwen4Exp transport migration under this goal.

Done when: test independently configured owners in both construction orders, interleaved
requests, strict/production selection and unsupported keys. Verify migrated hot methods no longer
reread their moved settings and exercise public generation with selected-route attribution. Existing
profile unit tests cover the current abstraction, not completion of this migration.

Registry misses may use only a declared fallback supporting the requested semantics; missing
capabilities must fail explicitly. Preserve four-axis ownership and identical eager/capture
decisions.

### RF-5 / R0187 — Choose compact decision schema and durable capture storage

Owner: `benchmarks/schemas/`.

Scope: `benchmarks/schemas/` — Choose compact decision schema and durable capture storage.

**Deferred storage/schema decision:** choose a retrievable destination for large captures and define
which fields belong in compact decisions versus referenced payloads. The proposed default decision
ceiling is 256 KiB, not an existing validation rule. Large accepted JSON results cannot be treated
as disposable logs merely because they exceed it. The provenance and published-command gates do not
impose that size limit.

Before migration, inventory paths, consumers, references, hashes and verdicts; separate raw
tensors/traces from summaries that existing validators consume. Keep current and linked decisions
available. External or LFS payloads need a SHA-256, retrieval metadata and an exercised retrieval
command. Ignored local storage alone is not a durable replacement for published evidence.

Done when: version the compact schema, test size enforcement and malformed references, replay
representative accepted/rejected decision validators after retrieval, and verify all existing
evidence links or explicit archival redirects. Only then remove duplicated captures from tracked
storage. Preserve historical bytes and decisions; do not rewrite measured results to fit a size
target.

### R0006 — Remaining Flash-Next batch capacity and scheduling decisions

Owner: `hipengine/generation/qwen4_exp_ar_batch.py`.

Scope: `QWEN4_EXP_BATCH_SLOT_POSITIONS`; `HIPENGINE_DECODE_PREFILL_TOKEN_BUDGET`; `HIPENGINE_ROUND_PREFILL_TOKEN_BUDGET`.

**Deferred capacity design:** `QWEN4_EXP_BATCH_SLOT_POSITIONS` still caps batch slot extent at
65,536 positions. Page per-position index storage through the shared block table before removing
that cap; preserve the c1 longer-request path until the replacement storage supports it. Check
below/at/above the cap, resource refusal, reuse and public route selection.

**Deferred scheduling policy:** choose a measured layer-time/chunk policy that bounds active-decode
prefill interference without operator tuning. The live `HIPENGINE_DECODE_PREFILL_TOKEN_BUDGET`
control remains distinct from idle prefill and the ordinary `HIPENGINE_ROUND_PREFILL_TOKEN_BUDGET`
override. Before retiring it, run `scripts/qwen38fn_prefill_interference.py` through `hipengine
serve` over short, medium and long prompts with zero, one and multiple decoding peers; satisfy the
campaign's frozen latency and prompt-cost criteria.

**Selected-down ownership implemented:** profile construction publishes the effective
Q8 selected-down choice on generator and runner; new lanes inherit it, and dispatch reads
owner state rather than `HIPENGINE_QWEN4_EXP_Q8_0_SELECTED_WMMA_DOWN`.
Production/recovery/restoration decisions and strict grouped/GEMV comparisons are preserved.
Profile isolation, batch forwarding and tile-map checks pass; see
[selected-owner audit](../worklog/entries/20261106T103209.831222Z-lhl-r0006-selected-owner-audit-6aa8a3.md).
Public production generation reached the selected grouped blockscale guarded owner and
closed with zero tracked allocations; see
[public route check](../worklog/entries/20261106T103511.593935Z-lhl-r0006-public-selected-75483f.md).
Keep map rebuild and capacity checks.

Done when: paged index storage clears the cap with boundary/resource/reuse checks;
interference policy meets the frozen campaign criteria.

### R0010 — Flash-Next physical MTP ownership and shared-target regression

Owner: `hipengine/generation/qwen4_exp_gguf.py`.

Scope: `tests/test_integration_server_controlled_speculation.py`,
`tests/test_unit_qwen4exp_mtp_submission.py`.

Done when: Deferred ownership design: replace single-cycle exclusive target/draft ownership only with a
snapshotable multi-request frontier that can restore surviving peers independently. Logical
concurrency and candidate rows are not physical request width. Resident-session reuse separately
requires explicit session ownership and rollback; explicit unsupported requests must fail before
work, not silently switch to K0. Verify cancellation, isolation and recovery through public requests
before changing either contract.

**Observed regression, deferred optimization:** `HIPENGINE_QWEN4_EXP_SHARED_MTP_TARGET` remains
opt-in because the measured gfx1151 eager shared pass was slower than separate execution. Python
layer submission, per-row/depth GDN copying and loss of AR graph replay are the recorded costs, not
proof that shared execution is unimplemented. Clearing command: `scripts/qwen38fn_mixed_economics.py
--widths 1,2,4,8 --arms ar,mixed` against `hipengine serve` with the variable set and unset. Retire
the rollback and enable the shared default once it meets or beats separate execution at every width,
with control/ownership gates intact.

### R0188 — SPECDEC2 whole-request compatibility seam

Owner: `hipengine/generation/engine_loop.py`.

Scope: `SubmitPollTextGenerator.submit_speculative_many_detailed()`, `VERIFY_CHAIN`.

**Provider inventory:** Qwen GGUF exposes staged adapter hooks through its resident runner;
Flash-Next exposes capability and cycle hooks through `Qwen4ExpServingMTP`; Gemma's built-in
provider exposes `generation_steps` through `Gemma4ResidentModelRunner` buffered decode.
Laguna DFlash uses generic children (R0011), not MTP compatibility. Providers attached without
these bounded interfaces can still reach whole-request compatibility. Inventory their attachment
and caller contracts before removing synchronous selection, post-hoc work metadata and duplicate
request/result ownership. Mixed-parameter compatibility admission now rolls back earlier children
on a later admission failure; see
`worklog/entries/20261106T090212.240760Z-lhl-r0188-admission-rollback-869685.md`.
The former RF-10 planning entry delegates direct-control retirement to this provider migration;
it does not require a separate scheduler implementation.

Done when: Preserve the [`SPECDEC2.md`](reference/SPECDEC2.md) S3 direct-c1 ID/cycle and exact
hidden/Conv/GDN/KV/cursor/following-AR gates, and S4 physical-c2/c4, late-admission/refill,
streaming, cancellation and ownership gates. Keep named direct controls and registered
strict/eager/serial kernel fallbacks. Verify staged providers never enter whole-request
compatibility and unsupported modes fail explicitly. Exercise migrated providers through public
generation before retiring their adapter; no provider support or runtime behavior changes here.

### R0190 — Retire prompt replay after provider lifecycle migration

Owner: `hipengine/generation/qwen35_gguf_mtp2.py`.

Scope: `_prompt_hidden_rows`.

**Deferred provider/lifecycle migration:** verify streamed prefix restore and copy-on-write, every
supported incremental-prefill/context transition, exact provider fingerprints, cancellation/failure
cleanup and complete same-suite non-regression. Then remove `_prompt_hidden_rows` and
`_catch_up_provider{,_batch}` from production selection, preserving a focused oracle where useful.
Inventory all replay consumers before removing storage.

Done when: The clearing gate must exercise `hipengine serve` with restored prefixes, incremental prefill,
cancellation and provider cleanup and confirm streaming actually ran. Unit adapter routing alone
does not close it. Keep explicit capability failures and strict replay semantics until consumers
migrate.

### R0205 — Finish profile-plan coverage before retiring compatibility selection

Owner: `hipengine/execution_profiles.py`.

Scope: `strict|production|batch_invariant`, `LLM.execution_profile_manifest_sha256`;
`HIPENGINE_EXECUTION_PROFILE`.

Done when: Deferred plan-coverage migration: register plans for every shipped model/backend/quant,
re-certifying or replacing non-exact defaults under their arithmetic gates. After a release window
verifies strict fallback and batch-invariant behavior, retire omitted-profile legacy selection and
duplicate environment adapters, retaining registered strict fallbacks. Verify public resolution and
fallback attribution across registered, failed and missing-plan cases before removing compatibility.

### R0531/R0532/R0533 — Remove the Inkling 2 rollback flags

Owner: `hipengine/generation/inkling2_gguf.py`.

Scope: `HIPENGINE_INKLING2_DEVICE_ROUTES`, `HIPENGINE_INKLING2_RESIDENT_DECODE`,
`HIPENGINE_INKLING2_DECODE_GRAPH`.

Since 2026-11-26 `production` turns all three on, on gfx1100 and gfx1151, after the numerical gate
passed on both
([decision](archive/EXECUTION-PROFILES-2026-12.md#216-inkling-2-mini-gguf-production-plan-2026-11-26)).
`fast` leaves them off, and `0` is the rollback. What still sets them: the arms of
`scripts/inkling2_profile_gate.py` and `scripts/inkling2_decode_pairs.py`, and
`tests/test_gpu_inkling2_device_block_routes.py`.

Keep the ordinary paths themselves: `strict` uses them, and so do several requests at once, capture,
undo and multi-row steps. The model holds one recorded graph, so a session switch records it again.
Native `aql` and `pm4` submission refuses the graph because of its copy nodes.

Done when: the two scripts and the test choose their arm by an explicit argument, `fast` uses the
same routes as `production` or is removed, and the three environment reads are gone. Run
`scripts/inkling2_gguf_task_check.py <model> --backend <backend> --reverse` on both backends; its
twelve requests in a row also guard against state left over from an earlier request.
