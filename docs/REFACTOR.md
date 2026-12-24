---
status: current
owns: Cleanup ledger for dead flags, duplicate dispatch paths, and fallback code to remove after optimal paths are proven.
---
# Refactor backlog

Only unfinished work belongs here. Remove an entry when its action or decision
is complete; keep implementation history and measurements in worklogs and Git.
An entry is not necessarily blocked: local design and implementation can start
before model-backed or hardware-specific completion checks. The
[per-entry prerequisite audit](../audit/refactor-sweep/2026-10-31-classification.md)
separates the next work from those completion dependencies.
Every entry names its owning repository path, concrete scope and completion
condition. `python3 scripts/docs/check_refactor.py` checks these fields, active
IDs, closed statuses and local links; it also runs in the documentation gate.
Preserve supported fallback paths and apply the verification rules in
[AGENTS.md](../AGENTS.md) and [EXECUTION-PROFILES.md](EXECUTION-PROFILES.md).

Scripts under `scripts/` are retained by default (lead decision, 2026-11-08). Retire one
only through a specific proposal that names the path, its current callers and doc
references, and its replacement command or why none is needed. Do not delete scripts in
unnamed batches.

## Dense Llama attention only tiles head_dim 128

Recorded 2026-10-27, rewritten 2026-10-28 when the flash route landed.
`hipengine/kernels/hip_gfx1100/attention/dense_flash_prefill.py` is the tiled
causal attention for dense Llama-family prompts and decode steps, and
`dense_causal_prefill_bf16` routes to it by default with the exact block kernel
as the strict fallback. Its K/V tile is fixed, so shared memory does not mention
the context and the path has no LDS-derived context ceiling; a null
`keep_mask` means "the causal mask", so a prompt does not materialize a
`tokens x keys` byte array either.

What remains: the tiled kernel's register tile is specialized for `head_dim`
128. Any other width falls back to the exact block attention, which is
LDS-bounded and needs a real mask -- `max_dense_prefill_tokens` derives its
prompt bound from that launcher's own admission rule, and `_DecodeScratch`
allocates an all-ones mask row only for that geometry. A dense checkpoint with a
different head width therefore serves the exact kernel's context bound, not the
checkpoint's.

Removal condition: tiled attention supports all admitted head widths. Keep the
exact fallback and its mask for explicitly requested strict arithmetic; remove
only geometry-driven mask allocation and bounds once they are unnecessary.
Validate with
`uv run pytest tests/test_gpu_llama_dense_prefill.py tests/test_gpu_llama_dense_decode.py`.


## Outstanding work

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

### R0534 — Retire the campaign output comparison switches

Owner: `scripts/qwen4exp_halo_box_campaign_ab.py`.

Scope: `--allow-cross-mode-drift` and `--require-exact-output`.

Done when: every route package declares its arithmetic or exact contract and
callers use it directly. Remove both switches and retain the exact packet test.

### R0529 — Stage Hy4 prefill expert routes on the device

Owner: `hipengine/runtime/hy4_device.py`.

Scope: `hipengine/runtime/hy4_device.py` (`_feedforward`, `_stage_routes`),
`hipengine/kernels/hip_gfx1151/hy4_glue.hip`.

Done when: a device kernel builds the sorted route pairs for a prompt chunk and
the pair-row consumer takes its pair count without a host read, so a prompt
chunk no longer synchronizes once per mixture layer. The greedy token IDs of a
512-token prompt match the host session at the tolerance recorded in
`tests/test_gpu_hy4_device.py`.

### R0527 — Run Hy4 sparse-index attention on the device

Owner: `hipengine/runtime/hy4_device.py`.

Scope: `hipengine/runtime/hy4_device.py` (`sparse_limit`, `_attention`),
`hipengine/runtime/hy4_attention.py`.

Done when: positions at and beyond `index_top_k` on indexed layers attend
through gathered key rows on the device, `sparse_limit` is gone, and a test
covers a request that crosses the threshold on both sides. `Hy4Session` stays
as the no-ROCm path.

### R0060 — Bind historical dense serving evidence when its artifact is available

Owner: `hipengine/models/qwen35.py`.

Scope: `hipengine/models/qwen35.py`, `artifact_execution_fingerprint`.

Done when: Deferred artifact dependency: obtain and verify the historical measured artifact, then run
`python3 scripts/gguf_execution_identity.py <artifact.gguf>` and record its fingerprint for evidence
attribution only. Preserve
`tests/test_unit_speculative_mtp_serving_capability.py::test_qwen36_dense_rows_without_identity_still_run_on_capability`
and `admission_basis="implementation"` in both modes. Never invent a fingerprint or use a
byte-digest match to conflate qwen36-dense and qwen38 execution identity.

### R0249/R0250 — Laguna public cache-owner validation

Owner: `scripts/laguna_public_correctness.py`.

Scope: `scripts/laguna_public_correctness.py` — Laguna public cache-owner validation.

Done when: Dependency: a local Laguna checkpoint and a gfx1100 runtime for public owner engagement. No
checkpoint is present at the repository's documented local paths. **Clearing action:** run `python
scripts/laguna_public_correctness.py "$LAGUNA_MODEL" --backend hip_gfx1100 --max-tokens 8 --output
/tmp/laguna-public.json` in the ROCm environment. Also exercise a sufficiently long public prefill
to engage the ordered-F32 owner and confirm resident-cache and activation-reuse selection,
blocking/stream/direct parity, and cleanup. Until then this is a validation deferral, not a claim
that the public path passed. It does not disable or restrict the implemented paths.

### R0273 — Laguna public packed-query validation

Owner: `scripts/laguna_public_correctness.py`.

Scope: `scripts/laguna_public_correctness.py` — Laguna public packed-query validation.

Done when: Dependency: the same unavailable Laguna checkpoint noted above, on gfx1151 for this packed-query
route. **Clearing action:** run `python scripts/laguna_public_correctness.py "$LAGUNA_MODEL"
--backend hip_gfx1151 --max-tokens 8 --output /tmp/laguna-packed-public.json` in the ROCm
environment, with a prompt reaching the dense-initial BLAS path. Confirm packed-query selection,
blocking/stream/direct parity and resource cleanup. Do not infer public engagement from leaf
numerical tests.

### R0275 — Laguna public softmax-owner validation

Owner: `hipengine/kernels/hip_gfx1151/`.

Scope: `hipengine/kernels/hip_gfx1151/` — Laguna public softmax-owner validation.

Done when: Dependency: the unavailable Laguna checkpoint noted for R0273. **Clearing action:** run the
R0273 gfx1151 public command with a dense-initial BLAS prompt, additionally confirming that the
backend-selected wave-per-row softmax executes. Check blocking/stream/direct parity and teardown.
Existing packed/wave/block leaf comparisons do not establish this public engagement.

### R0274 — Laguna public packed-query producer validation

Owner: `scripts/laguna_public_correctness.py`.

Scope: `scripts/laguna_public_correctness.py` — Laguna public packed-query producer validation.

Done when: Dependency: the unavailable Laguna checkpoint noted for R0273. **Clearing action:** run the
R0273 gfx1151 public gate with a dense-initial BLAS prompt and confirm direct packed-query
production for the eligible tiles, generic production for other rows, output parity and clean
teardown.

### R0248 — Laguna public cache regression after H7Y retirement

Owner: `scripts/laguna_public_correctness.py`.

Scope: `scripts/laguna_public_correctness.py` — Laguna public cache regression after H7Y retirement.

Done when: Dependency: the unavailable Laguna checkpoint noted for R0249/R0250. **Clearing action:** run
their gfx1100 public generation gate with a prefill long enough to exercise H6Z/H6W, confirm the
selected variants and natural-cache allocation lifecycle, and compare blocking/stream/direct
outputs. The removed H7Y route must not be selected or allocate mirrors.

### R0276 — Public Q4/Q6 tile-policy validation

Owner: `tests/test_unit_q6_wmma_tile_retirement.py`.

Scope: `tests/test_unit_q6_wmma_tile_retirement.py` — Public Q4/Q6 tile-policy validation.

Done when: Dependency: the unavailable Laguna checkpoint. **Clearing action:** run the R0273 gfx1151 public
gate with the retired `HIPENGINE_GGUF_Q6_K_DENSE_WMMA_TILE=64x16` input deliberately set; it must
be inert. Trace Q6 WMMA launches and confirm the backend's default tile still runs, outputs match
the unset control, and teardown is clean. Repeat with the retired
`HIPENGINE_GGUF_Q4_K_DENSE_WMMA_TILE=64x16` input and confirm shape-selected Q4 tiles are unchanged.
Explicit primitive tile arguments remain supported and are not the subject of this negative control.

### R0271 — Scaled F16 comparison retention and public validation

Owner: `scripts/laguna_grouped_down_category_bench.py`.

Scope: `prefill_350_candidate`; `scripts/laguna_grouped_down_category_bench.py`.

**Reference diagnostic:** retain `prefill_350_candidate` under
`scripts/laguna_grouped_down_category_bench.py` as the named scaled-F16 comparison owner;
its control and candidate remain distinct from range-direct. The route-retirement decision is
closed as intentional reference code. See
`worklog/entries/20261031T202627.067172Z-subagent-r0271-r0271-scaled-f16-diagnostic-0ff940.md`.

Done when: Validation dependency: a local Laguna checkpoint. Run the R0273 gfx1151 public command and
confirm range-direct selection, output parity and teardown.

### R0177 / R0292 — Public planar-Q6 chunk-policy validation

Owner: `hipengine/runtime/qwen35_gguf_runner.py`.

Scope: `_small_b_rowtile_chunks`.

The gfx1100 defaults-only direct and HTTP checks are complete. Both exercised the
planar Q6 root at eight requests and a non-divisible packed width; outputs matched
the registered four-row composition and allocations returned to baseline. The
same width-eight Japanese translation case disagreed with autoregressive decode
under both chunk policies; investigate that separately under R0509. See the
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

### R0219 — Source-F16 packed-prefill integration and rollback decision

Owner: `hipengine/runtime/qwen35_gguf_runner.py`.

Scope: `q6_f16_*`, `use_t16_f16_rocblas_prefill=False`.

gfx1151 no longer uses this route (2026-12-22): its K16 consumer made 512-row Qwen3.8-27B prefill
calls three times slower than the T16 owners, with identical tokens and logprobs. The gfx1151
certification scope is therefore closed, and only gfx1100 still selects source-F16.

Done when: gfx1100 either drops the route the same way after an A/B there, or keeps it on that
evidence. The gfx1100 public selected-route and numerical checks are complete (recorded below).
The request-row-scoped packed owner and geometry-based admission are implemented. On gfx1151, the repaired bounded K16 consumer passes the canonical/category-heldout
incremental parent comparison and public `LLM.generate_detailed()` at non-anchor, 512/1K/4K and
mixed lengths with selected-route and cleanup evidence; see
`worklog/entries/20261031T190151.817522Z-lhl-r0219-k16-accumulation-eecd1d.md`.
On gfx1100, the public shape matrix (17/511/512/517/1024/1031/4096 plus pairs 517+1031, 600+600,
517+4096) with the Q4 row ceiling and ordered pair-only operand policy, the full-logit
strict-teacher/category/repeat/isolation (288 rows, 2 repeats), rocprofv3 launch attribution, and
the public `LLM.generate_detailed()` surface all pass byte-exact (KL 0, top-1 100%, generated IDs
unchanged) against the same-production source-F16-disabled control; see
`worklog/entries/20261111T171418.114531Z-lhl-r0219-source-f16-gfx1100-6c7056.md`.
These same-production source-off comparisons are incremental parent-parity / selected-route
evidence, not a named-strict profile certification. Preserve the supported quant-neutral
constructor opt-out for numerical diagnostics; automatic source-F16 remains enabled. Do not repeat
the completed FP16/FP32/publication-order diagnostics or gate compatible artifacts on file identity.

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

### R0258 — Laguna grouped-IQ diagnostic chain and policy normalization

Owner: `hipengine/kernels/hip_gfx1100/__init__.py`.

Scope: `hipengine/kernels/hip_gfx1100/__init__.py`.

Done when: Decision needed: retain the older exact diagnostic variants and their launch-interface mappings,
or retire them with the comparison callers. Tests for H5Q/H5Z/H6D/H6F/H6I/H6P/H6Q/H6R still exercise
that chain. Folding the maps into a source selector must preserve the distinction between active-
expert and generic grouped interfaces; deleting interface entries alone can select a registered
function with the wrong operands. The role and quant maps do not allocate another weight payload or
workspace. **Clearing action:** inventory variant-specific test/profile callers, decide which
diagnostics remain supported, and remove only unused registrations, bodies, mappings and fixtures
together. Alternatively, normalize stable maps without changing selected function/interface
identities over all shape, role, missing-registration and backend cases. Run
`tests/test_unit_laguna_h6t_source_default.py`, `tests/test_unit_laguna_h6l_source_default.py`,
`tests/test_unit_laguna_h6c_source_default.py` and affected variant tests, then `python
scripts/laguna_public_correctness.py "$LAGUNA_MODEL" --backend hip_gfx1100 --max-tokens 8 --output
/tmp/laguna-grouped-public.json` with a bulk prompt that engages grouped prefill. The local
checkpoint dependency is recorded at R0249/R0250. Preserve Qwen GGUF's independent consumers of
shared IQ primitives, exact fallbacks and current defaults.

### R0259 — Laguna exact SWA and preappend policy normalization

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `tests/test_unit_laguna_h5r_runtime_policy.py`; `tests/test_unit_laguna_h6a_runtime_policy.py`; `tests/test_unit_laguna_h6a_source_default.py`.

Done when: Bounded backend role maps remain the supported representation, documented in
`reference/KVCACHE.md` "Laguna prefill append ordering"; no selector normalization is planned.
Host resolution, tile bounds and launch-interface checks pass, but the runner wiring is only
source-inspected. Remaining: public bulk-prefill selected function, output/state and teardown on
the applicable backend using R0249/R0250's command and missing checkpoint dependency. Include
starts 0/128/256 and unrelated positions, wrap/partial chunks, verifier/continuation and explicit
variants. Preserve absent-versus-empty and independent global/SWA override semantics, span-aware
primitive fallbacks and separately owned online arithmetic. The scratch requirement accessor now
returns the Boolean the runner consumes; device selection and state remain part of the public gate.

### R0264 — Laguna full-score long-attention diagnostic retirement

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `prefill_block_attention_hipblaslt=False/True`.

**Implemented separation:** immutable `LagunaLongAttentionPolicy` resolves construction choices;
the long-context profiler passes it explicitly. Route selection names bounded versus full-score
owners without changing legacy defaults, geometry, short-route precedence or generic fallback.
Host policy/runner/profile checks pass; lazy-owner tests cover independent allocation, same-width
reuse and incompatible-width rejection. See
`worklog/entries/20261106T143423.875861Z-lhl-r0264-lazy-owners-fa51c1.md`.

**Caller inventory:** the long-context profiler still supports both comparisons. The long-context
ceiling owns an explicit optional `block_context`; it and the SWA ceiling both call
`algorithm_counts`. Those APIs are live comparison dependencies, not unused full-score-only code.

**Remaining:** choose whether to retain full-score as a supported diagnostic or retire its
comparison/ceiling callers. Until that decision, preserve the working oracle and shared algorithm
APIs. Public long-prefill output/state/cleanup validation needs the checkpoint in R0249/R0250.

Done when: separate full-score diagnostics from long-attention execution policy before removal.
`prefill_long_attention_hipblaslt` and `LAGUNA_PREFILL_LONG_ATTENTION_HIPBLASLT` currently enable
the bounded route too; deleting them as though they only enabled the old owner would disable
production long attention. **Decision needed:** retain full-score as a supported diagnostic, or
retire its comparison/ceiling callers. **Clearing action:** if retired, migrate the profile control
to bounded versus generic span-aware execution, preserve bounded width/context policy, and remove
only full-score lazy allocation/accounting/close plus unused controls. Audit shared algorithm
callers in both long-context and SWA ceiling harnesses before narrowing that API. Run
`tests/test_unit_laguna_long_context_profile.py` and `tests/test_gpu_laguna_kv_attention.py`; on
gfx1151 compare public long prefill output/state and cleanup with prompts both inside and beyond the
block boundary, including non-aligned tails, continuation and generic misses. Use R0249/R0250's
public command/checkpoint dependency. Keep rolling SWA, short attention, generic `KVLiveSpans`
fallback and bounded scratch.

### R0265/R0266/R0267 — Laguna attention geometry and layout controls

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `prefill_global_attention_chunk_size`.

Done when: complete the actual-weight public lifecycle matrix below. Retain explicit
constructor/profile controls as geometry policy and supported diagnostics. The profile
harness owns generic-versus-selected SWA and dense-contiguous comparisons through
`prefill_attention_diagnostic()` in its `ExitStack`; success and failure restore the
owner before close. Global attention rows are constructor-time resource sizing, not
an arithmetic comparison override. Keep backend width defaults, matrix-capacity
validation, bounded allocation and full `KVLiveSpans` fallbacks.

**Clearing action:** with R0249/R0250's checkpoint, run public dense and rolling/wrapped
prompts, non-aligned tails, continuation, verifier and shape misses on each applicable
backend. Confirm selected width, owner/layout, output/state and cleanup. Runner,
profile and diagnostic-scope tests cover nested failure, partial setup failure and
independent owners; they do not replace this actual-weight run. Global query geometry
is a resource choice, not an evidence allowlist; do not remove a supported width
merely because a benchmark did not cover it.

### R0269 — Laguna MoE scheduling diagnostic controls

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `scripts/laguna_long_context_profile.py`; `tests/test_unit_laguna_gguf_runner.py`; `tests/test_unit_laguna_long_context_profile.py`.

Done when: validate the supported constructor/profile diagnostics through the
public lifecycle matrix below. `scripts/laguna_long_context_profile.py` owns
explicit sequential/concurrent, after-router and low-priority comparisons.
`LagunaGGUFResidentSession` owns the resulting streams/events from construction
to close, including constructor-failure cleanup. Concurrency and priority are
resource-construction policy, not redundant live mutation interfaces; retain
the sequential and priority-0 controls and automatic queue-capacity fallback.
The after-router setter only changes launch ordering, not resource ownership.

**Clearing action:** with the checkpoint at R0249/R0250, compare public single-
and multi-row eager/graph execution, queue limits, cancellation and shutdown.
Confirm stream/event dependencies and cleanup, not just token equality. The
runner/profile unit bundle covers queue admission, priority and resource owners;
it does not replace the missing actual-weight public run.

### R0270 — Laguna selected-MMQ diagnostic modes

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `mmq64x32_d4_f32`.

Done when: validate the supported comparison modes through the public model gate
below. Retain D8, D4x2/D4x3 and independent down modes: publication isolation arms
select plain D8/D4 against wave-column defaults, the category benchmark owns direct,
adaptive/fused grouped-smallm and cumulative MMQ lanes, and primitive tests own the
residual-pass comparisons. These are distinct arithmetic/staging comparisons, not
redundant aliases. The rejected one-plane D4 gate/up selector remains removed;
its independent D4 down primitive is still supported.

R0281's grouped-down row uses the same `set_selected_down_mode()` owner. Its old
grouped-only default description does not replace current package policy. Preserve
strict fallbacks and down primitives shared with production. Category-session
configuration closes its newly constructed owner if selected-mode or cumulative-lane
setup fails; successful setup transfers ownership to the caller.

**Clearing action:** with R0249/R0250's checkpoint, run the applicable-backend public
model gate with non-aligned small/large rows, quant/shape misses, continuation and
cleanup. Selected-mode, category/publication and host MoE tests cover the diagnostic
interfaces; they do not establish actual-weight model parity. No reader/mode removal
is required while these comparisons remain maintained.

### R0281-ATTN — Laguna prefill/decode variant interfaces

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `global_prefill_variant`; `swa_prefill_variant`; `swa_decode_variant`.

Done when: complete R0249/R0250's actual-weight public gate below. Retain these
explicit constructor diagnostics: grouped-down categories compare exact spans,
online qrow2 and wider qrow4 routes; publication arms isolate global/SWA prefill;
SWA leaf and ceiling harnesses select their own reference/candidate; target-AR
forwards requests and DFlash reports resolved target variants. Resolvers validate
implemented names, while omitted requests use independent backend package defaults.
No shared mutable selector or redundant alias requires migration here.

**Clearing action:** with the Laguna checkpoint, run public wrapped SWA,
dense/global and non-dense spans, empty/short/partial rows, continuation, verifier
rows and cleanup on each applicable backend. Runner, category, target-AR and DFlash
unit tests pass for the interfaces; primitive tests are separate from actual-weight
validation. Preserve independent exact fallbacks and do not collapse them into
online arithmetic during interface cleanup.

### R0281-D12 — Q5 constructor retirement public validation

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `use_q5_wave32x2_output`, `use_q5_wave32x2_query_gate`.

Done when: Remaining validation: use the local checkpoint dependency at R0249/R0250 to exercise
`LLM.generate()` on gfx1100 and gfx1151. Confirm selected Q5 attention-output/query-gate variants,
one-token and multi-row fallback behavior, continuation and allocation cleanup. Do not revive
constructor controls or gate implemented execution because the checkpoint is absent.

### R0281-Q5META — Q5 metadata comparison interface

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `laguna_target_ar_bench.py`, `use_q5_fixed_meta_output`, `use_q5_fixed_meta_query_gate`,
`use_q5_shared_fixed_meta`.

Done when: complete primitive and actual-weight binding checks below. Retain these
constructor/CLI diagnostics: output, query/gate and shared-pair metadata comparisons
select independent roles, not aliases. Both target-AR construction sites now use
one forwarding helper; effective result fields remain separate. Resolver and harness
tests cover each independent opt-out and backend-default preservation.

**Clearing action:** exercise query/gate with mixed quad disabled or unavailable
and the shared pair independently at runtime; preserve coefficient-publication and
pack8 routes, multi-row/shape/key fallbacks and backend defaults. Run the corresponding
primitive GPU comparisons and R0249/R0250's public generation/lifecycle gate.
Host Q5 control, runner, target-AR, SWAR-pair and mixed-pair unit tests pass.
The gfx1151 fixed-metadata singleton and BF16/F32 shared-pair primitive comparisons
also pass against independent references. Actual-weight route engagement still
requires the Laguna checkpoint; gfx1100 checks require that hardware.

### R0281-MIXED — Mixed-projection comparison levels

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `laguna_target_ar_bench.py`, `use_mixed_q5_q6_attention`,
`use_mixed_q6_fixed_meta_attention`, `use_mixed_local32_fixed_meta_attention`.

Done when: complete actual-weight public binding/lifecycle checks with the
R0249/R0250 checkpoint, then the gfx1100 device checks on that hardware. Retain
these constructor/CLI diagnostics: local32, fixed-Q6 and generic comparison levels
have distinct fallback semantics. Both target-AR construction sites forward the
three choices independently and report their effective values separately.

Host tests cover local32 hit/miss ordering with fixed-Q6 either enabled or disabled,
and direct fixed-Q6/generic selection with local32 off. The runner, target-AR,
mixed-pair and SWAR-pair unit bundle passes; gfx1151 mixed primitive comparisons
pass at role shapes, including the Q6/Q8 tuple and local32/fixed-metadata parity.
Preserve full quad disable, layer-47 tuple handling, multi-row and missing-key
fallbacks. Primitive evidence does not replace public route engagement.

### R0281-Q4HEAD — Scalar Q4 head comparison control

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `use_q4_lm_head_local32_fixed_meta`, `_project_and_sample()`, `_project_rows_last()`,
`_project_rows_all()`.

Done when: validate the supported scalar-Q4 diagnostic through the checkpoint-dependent
public continuation/lifecycle gate at R0249/R0250. The constructor owns the resolved
variant; `scripts/laguna_target_ar_bench.py` passes its CLI opt-out at both construction
sites and records effective selection. Keep that comparison: scalar full-logit decode
uses the registered variant, while bulk/verifier projection keeps its independent
selection. Runner, target-AR and dispatcher unit tests cover selection and missing-key
fallback; those host tests are not actual-weight Q4 output validation. Preserve exact
fallback bodies and backend capability behavior. Exercise actual Q4 full logits; do
not treat a Q6 producer-top1 run as exercising this Q4 path.

### R0281-IQ3 — c1 IQ3 schedule comparison interface

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `wave10_fused`, `wave4_reduce`, `serial_weighted`, `iq3_c1_down_schedule`.

Done when: complete exact primitive and public c1/multi-row continuation/cleanup
checks with the R0249/R0250 checkpoint. The constructor and kernel plan own the
resolved schedule; target-AR passes its explicit CLI comparison at both construction
sites and records the effective mode. Keep `wave10_fused`, `wave4_reduce` and
`serial_weighted` as supported independent diagnostics, including the wave10-miss
serial fallback and wave4 producer/reducer. Runner/target-AR host tests cover
selection and invalid/removed modes, not actual-weight arithmetic. Run the guarded
`test_laguna_iq3_*` schedule nodes in `tests/test_live_laguna_moe_gpu.py` in the ROCm
environment. Preserve unsupported/backend fallbacks, grouped-prefill consumers and
independent verifier tiles.

### R0281-SPLIT / R0339 — Split-attention and tile16 comparison controls

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `tests/test_gpu_laguna_kv_attention.py`.

**Interface decision:** retain explicit crossover/disable constructor and CLI controls as
supported resource and profiling policy. They are already owner-bound inputs shared with the
session allocator, not ambient environment transport. Preserve both harnesses/result fields,
workspace lifetime, invalid-combination errors, package defaults and registered score/token4
fallbacks. See `worklog/entries/20261105T221358.471073Z-lhl-laguna-attention-interface-7e6394.md`.

Done when: supply the Laguna checkpoint for R0249/R0250 public generation,
wrap/continuation, route attribution and allocation cleanup. Local host/fake-runtime,
split/tile16 CPU-oracle crossover and multi-row wrap checks pass on gfx1151; see
`worklog/entries/20261105T221706.111110Z-lhl-laguna-attention-validation-21ff11.md`.
The checkpoint is absent from the local model store; no runtime admission gate is added.

### R0281-FUSION / R0338 — Attention fusion and reducer comparison controls

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `tests/test_gpu_laguna_kv_attention.py`; `tests/test_unit_laguna_global_head_wave0_tree_runtime.py`.

**Interface decision:** retain each explicit constructor/CLI comparison as a supported
diagnostic. Preserve target-AR construction sites/result fields and long-context profile controls,
fusion dependency errors, resolved-variant reporting and unfused chains. These inputs are already
owner-bound, so no environment migration is needed. See
`worklog/entries/20261105T221358.471073Z-lhl-laguna-attention-interface-7e6394.md`.

**Validation remaining:** supply the absent Laguna checkpoint and run R0249/R0250
public continuation/lifecycle with selected-route attribution. Local host/fake-runtime,
head/KV and split-gate fused/unfused, wave-local/shared-statistics and wrap/multi-row
primitive checks pass on gfx1151; see
`worklog/entries/20261105T221706.111110Z-lhl-laguna-attention-validation-21ff11.md`.

Done when: Wave-local reduction requires split attention and split-gate fusion. Gate-fusion comparisons must
disable wave-local too; preserve named dependency errors and the shared-statistics fallback.

### R0281-IQ2 — c1 IQ2 grid comparison control

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `use_iq2_grid64`.

Done when: complete exact primitive comparisons and the R0249/R0250 public
continuation/lifecycle gate with c1 route attribution. Retain the constructor/CLI
compact-grid comparison as a supported diagnostic: the constructor resolves it into
`LagunaMoEKernelPlan.c1_selected_gate_up_routes`; target-AR passes it at both
construction sites and reports the effective value. Host route tests verify that
on/off choices leave grouped-prefill and multi-row keys unchanged. Preserve raw-IQ
allocation ABI and registered fallbacks. Do not reintroduce rejected local64 runtime
controls. Actual-weight validation requires the Laguna checkpoint, not additional
selector migration.

### R0281-DFLASH — Verifier tiles and shared true-AR mismatch

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `iq3_selected_down_tile`, `laguna_dflash_category_bench.py`.

Done when: Unresolved failure: the historical gfx1151 packet
`benchmarks/results/2026-08-20-gfx1151-laguna-dflash-iq3-tile4-rejected.json` records identical
true-AR mismatches under tile1 and tile4, not a tile4 trajectory regression. It does not establish a
current-stack verdict. **Clearing action:** with the local target checkpoint noted at R0249/R0250
and its DFlash drafter available, run `python scripts/laguna_dflash_category_bench.py
"$LAGUNA_MODEL" "$LAGUNA_DRAFTER" --backend hip_gfx1151 --direct-gguf --iq3-selected-down-tile 1
--output /tmp/laguna-dflash-current.json`. Preserve the fixed-horizon equality and request-reset
checks; if the mismatch reproduces, trace the first divergent verifier/prefill/commit state rather
than attributing it to the output tile. Then run the public blocking/streaming DFlash gate and
verify continuation, cancellation and allocation cleanup.

Keep the working gfx1100 tile route and exact tile1 fallback. Decide whether the explicit tile
control remains a supported diagnostic or moves with its category caller to a scoped verifier
policy; do not add identity-based admission or disable working execution because a measurement is
absent.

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

### R0313 / R0314 / R0315 / R0316 / R0318 / R0320 — Laguna legacy MMQ selector migration

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `mmq128x32_d8_f32_rowvec`, `mmq64x32_d4_f32_rowvec`, `mmq128x32_d8_f32_wavecols`,
`mmq64x32_d4_f32_wavecols_q4`, `mmq64x32_d4_f32_wavecols_direct_q4`,
`mmq128x32_d8_f32_wavecols_direct_doublebuf`.

**Blocker:** selector retirement must migrate those numerical comparisons to explicit primitive
ownership and validate the user-facing route. The configured
`~/models/gguf/laguna-s-2.1-Q4_K_M.gguf` artifact and the live fixture's
`/models/gguf/Laguna-S-2.1-UD-Q2_K_XL.gguf` are unavailable on this host. This is a local
validation-resource blocker, not an admission restriction or a reason to disable the existing
default.

Done when: provide an implemented Laguna model artifact, remove the legacy names from
resolver/fusion/config tables, migrate the generalized comparison harness's default pair, and
preserve the low-level row-vector and double-buffer references in the Q4/Q6 GPU fixture. Run
selected-MMQ, runner, publication and grouped-prefill contracts plus the full MoE quant-oracle
nodes; then exercise `LLM.generate()` at short, boundary-neighbor and unrelated prompt sizes,
recording selected defaults, output parity and cleanup. Keep historical publication normalization
and the separate Q6 row-vector implementation.

### R0319 — Laguna serial compaction comparison ownership

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `scripts/laguna_group_compact_parallel_ab.py`.

**Host migration complete:** the A/B harness uses `group_compact_diagnostic` for warmup
and measured calls; the persistent session setter is removed. Serial/parallel primitive
arguments remain explicit numerical oracles, and historical result labels are unchanged.
Compaction/source-default/runner host checks pass (119 tests); synthetic full-MoE Q4/Q6
numerical contracts pass on gfx1151. See
`worklog/entries/20261106T122018.828940Z-lhl-r0319-compaction-setter-681e08.md`.

**Remaining dependency:** public default-selection metadata/output/cleanup validation
needs an accessible Laguna checkpoint; configured local benchmark/live artifacts are absent.
Do not remove serial primitive references or repeat completed session migration.

Done when: migrate the A/B harness, numerical fixtures and session setter together; run
compaction comparison, source-default, runner and full MoE numerical contracts, then public
`LLM.generate()` with default selection, metadata/output equality and cleanup checks. Do not
silently route a requested serial comparison through parallel after retiring the selector.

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

### R0368 — LC-D3 global geometry diagnostics and unused repair separation

Owner: `scripts/laguna_global_issue_diagnostic.py`.

Scope: `scripts/laguna_global_issue_diagnostic.py` — LC-D3 global geometry diagnostics and unused repair separation.

**Local cleanup complete:** retain explicit geometry comparisons. The unused repair kernel,
reverse-association probe, aliased repair-mask writes and misleading leaf repair counters are
removed. Partial-output layout and forward accumulation remain unchanged. Both compensation
modes and normalized/deferred merges have matching pre/post context and gated-output hashes
at live lengths 3997, 4095, 4096, 4097 and 6131 on gfx1151. Host and device suites pass;
see `worklog/entries/20261105T224402.566213Z-lhl-r0368-repair-2b6a03.md`.

Done when: supply the absent Laguna checkpoint and run public generation with route attribution,
teacher logits, KV metadata, reset/reuse and teardown. Preserve broader production numerical
contracts; unchanged primitive hashes do not establish a new profile or full-model result.

### R0367 — Selected gate/up halfdot and exact-teacher ownership

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `use_selected_halfdot_decode`.

**Interface decision:** retain the constructor rollback and maintained leaf/correctness
selectors as supported diagnostics. The constructor resolves backend defaults once per session;
paired singleton routing consumes that choice, while wider rows keep the exact fallback.
Candidate/repeat sessions and the explicit exact-teacher session remain independent. Preserve
both registered implementations; no arithmetic or default changes.

Done when: supply the absent Laguna checkpoint/oracle and run
`uv run python scripts/laguna_gguf_correctness.py --backend hip_gfx1151 --selected-halfdot`,
then public default/exact generation with aligned teacher logits, selected routes, reset/reuse
and teardown. Local 117-test host bundle and natural/interleaved GPU primitive oracle pass
on gfx1151; see `worklog/entries/20261105T223602.134441Z-lhl-r0367-owner-94a7e0.md`.

### R0354 — Paired expert cache and ordinary-layout migration

Owner: `hipengine/loading/laguna_gguf_materialize.py`.

Scope: `tiles_dual`.

**Remaining work:** the `laguna-repacked-v1` writer still persists independent `tiles` payloads.
`_materialize_q4_t16_dual_pair` must read and interleave those at load time. Add a versioned paired
cache payload that replaces both stored matrices, with no duplicate pair, while retaining
raw/partial cache loading. Migrate the leaf scripts that directly read manifest `entries` and
ordinary `tiles` before retiring legacy cache acceptance or the public
`use_q4_expert_t16_dual_interleaved=False` / `--ordinary-q4-expert-t16` controls. The natural-tile8
comparison also intentionally requests ordinary residents; its replacement must preserve that
distinct reference route (R0341).

Done when: bind writer/open/reload and direct-manifest consumers to paired ownership,
validate both cache versions and raw/partial-source loads, then run paired/ordinary primitive
oracles and public `LLM.generate()` decode and prefill with byte/state/resource checks. Remove the
ordinary seam only after its callers migrate. Local ROCm/Laguna resources for the real numerical and
public runs remain unavailable as recorded by R0340/R0273.

### R0353 — SWA value-tail reference ownership

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `LLM.generate()`.

**Remaining work:** separate diagnostic-only instantiations/wrappers from the production build
without removing the shared template or live predecessor oracles. Keep the generalized leaf harness
and its parser/result readers until replacement comparisons select the same symbols.

Done when: run value-tail reference, SWA issue and KV attention host contracts. On ROCm,
execute standalone/local512/V-stage128/dual-tail leaf pairs and primitive oracles, including
allocation/event failure cleanup, then public `LLM.generate()` confirming the default compound route
and full state/resource parity. Use the configured ROCm environment; the Laguna checkpoint
remains a dependency for the model-backed checks in R0340/R0273.

### R0349–R0351 — Global exp/mixed32 diagnostic migration

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `LLM.generate()`.

**Host migration complete:** profiler arms select explicit registered references through
`global_issue_arm`; the three persistent setters are removed. Diagnostic scopes restore one
cache-owned reference slot without changing production prerequisite or successor flags. Generic
capacity and peer-backend routes remain available.

**Validation:** global issue/profiler/runner contracts pass, as does the maintained primitive
CPU-oracle case on gfx1151. Device owner-versus-registered-primitive checks cover both arms of
each pair across live126/127/576/3999/4000/4001 and capacity4095/4096/4097. These dispatch checks
are distinct from independent arithmetic oracles. See
`worklog/entries/20261106T133146.186131Z-lhl-r0349-boundaries-ce03f0.md`.

**Remaining dependency:** public `LLM.generate()` selected-symbol, full-state and teardown
validation needs an accessible Laguna checkpoint; configured local artifacts are absent.
ROCm gfx1151 is available. Reference primitives remain in production builds pending that check.

Done when: run global issue, profiler, runner and KV attention contracts; on ROCm,
exercise each pair against its registered primitive oracle on both sides of split/live4000 and
capacity-4096 boundaries. Then run public `LLM.generate()` with the default successor selected,
checking complete state, selected symbols and resource teardown before retiring controls or moving
reference primitives out of production builds.

### R0343–R0348 — SWA issue-schedule diagnostic migration

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `LLM.generate()`.

**Host migration complete:** profiler comparisons use `swa_issue_arm` to select explicit
registered references. Six persistent setters and temporary production-flag mutation are removed;
nested and failed scopes restore one cache-owned reference slot. Unsaturated, generic-shape and
peer-backend routes retain their production policy.

**Validation:** affected host contracts pass. The maintained primitive CPU oracle passes on
gfx1151, and owner-versus-registered-primitive checks cover all six pairs and both arms at
positions382/510/511/777 (unsaturated, saturated and wrapped). These dispatch checks are distinct
from independent arithmetic oracles. See
`worklog/entries/20261106T134323.488026Z-lhl-r0343-device-cf6afa.md`.

**Remaining dependency:** public `LLM.generate()` default-successor selected-symbol, full-state
and teardown checks need an accessible Laguna checkpoint; configured local artifacts are absent.
ROCm gfx1151 is available. Reference primitives remain in production builds pending that check.

Done when: run SWA issue-scope, KV attention, runner and profiler contracts. On ROCm,
execute each repaired pair against its registered primitive oracle, including
unsaturated/saturated/wrapped rings and resource cleanup; then public `LLM.generate()` with the
default successor route. Confirm symbols, full-state parity and teardown before retiring the six
public controls or moving reference-only primitives out of production builds.

### R0341 — Laguna natural tile8 diagnostic ownership

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `LLM.generate()`.

**Host migration complete:** the profiler selects each comparison arm with
`selected_natural_tile8_diagnostic`; persistent setter and constructor override are removed.
Backend package defaults and ordinary natural16/tile8 reference bodies are unchanged.
Result metadata names the scoped owner and preserves the historical comparison basis.
Host tile8-comparison, runner and profiler contracts pass (127 tests); see
`worklog/entries/20261106T121454.078780Z-lhl-r0341-tile8-constructor-055760.md`.

**Remaining dependency:** actual-weight/full-state and public ordinary/dual validation
needs an accessible Laguna checkpoint. The configured benchmark and live-fixture paths
are absent locally; ROCm is available on gfx1151. Do not repeat completed host migration.

Done when: run tile8-comparison, runner, profiler and MoE numerical contracts; execute the
repaired paired comparison on a ROCm host with an available Laguna artifact. Confirm distinct
selected symbols, full-state parity and cleanup, then public `LLM.generate()` on default dual
residency and ordinary diagnostic residency. Migrate result readers with the diagnostic owner; do
not silently compare the same interleaved route twice.

### R0340 — Source-F16 decode comparison migration and shape validation

Owner: `hipengine/runtime/f16_weight_linear.py`.

Scope: `HIPENGINE_LAGUNA_F16_DECODE`.

**Comparison migration implemented:** `f16_decode_strategy(...)` supplies context-local
selection, and the long-context profiler no longer mutates the process environment for
baseline/candidate comparisons. The environment control remains a compatibility input.
See `worklog/entries/20261106T112718.560230Z-lhl-r0340-decode-scope-b2f8f1.md`.
The gfx1100 GPU leaf shape matrix is complete: `tests/test_gpu_laguna_f16_projection.py` 50/50 pass
on the physical gfx1100 ROCm host (onebarrier/fixedk/nontemporal vs GEMV byte-exact at generic K
256/512/3071/3073/4096/9217 and fixed K 3072/6144/9216, single/dual/triple/quad, tiled bit-exact,
wmma quality gates, alternate launch widths threads 64/128/256), plus 182 shape-policy/projection/
runner/profiler unit tests; see
`worklog/entries/20261111T172439.497624Z-lhl-r0340-f16-decode-gfx1100-9a8eef.md`.
Real public model validation still needs the Laguna artifact (R0273), deferred to a gfx1151 machine.

Done when: the shape-policy, F16 projection, backend, runner and profiler tests and the ROCm-host
generic-K/single/triple/alternate-launch-width GEMV-oracle matrix are complete on gfx1100 (recorded
above). The remaining scope is the public `LLM.generate()` selected-variant/output/teardown check
with the Laguna artifact (R0273), deferred to gfx1151. Preserve generic registered owners and
explicit capability failures during selector migration.

### R0336 — Laguna packed-output comparison migration

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `LLM.generate()`.

**Comparison migration implemented:** the dedicated harness uses owner-local
`packed_attention_diagnostic(...)` for warmup and measured runs, without package-global
mutation or a constructor override. Backend defaults and generic unpack/gate primitives
are unchanged. Host route, restoration and cleanup checks pass; device/full-state and
public validation still require the absent Laguna artifact (R0273/R0274).

Done when: run packed-output, producer-retirement, runner and long context profile host
checks; execute the repaired paired comparison with an available Laguna artifact and confirm
distinct packed/generic gate routes, full-state equality and cleanup. Exercise public
`LLM.generate()` with varied lengths including partial tiles. Keep paired result readers on the
explicit owner scope without changing backend defaults.

### R0333–R0335 — Laguna Q4 P8 and sum comparison ownership

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `LLM.generate()`.

**Host migration complete:** Q4 sum comparisons use `q4_activation_sums_diagnostic`;
selected gate/down references use `selected_moe_diagnostic`. Persistent setters and the
unused Q4 sum constructor override are removed. Generalized, rows64, grouped-prefill,
category/cumulative-oracle, matrix and profiler callers use restoring scopes. Production
P8 thresholds, non-P8 sub-512 bodies, leaf sidecar producers/consumers and result labels
are unchanged. See
`worklog/entries/20261106T131437.754459Z-lhl-r0333-selected-setters-3e855a.md`.

**Remaining dependency:** generalized actual-weight P8/non-P8 and sums comparisons,
plus public varied-chunk selection/full-state/cleanup checks, need an accessible Laguna
checkpoint; configured local artifacts are absent. Host affected/leaf checks and synthetic
full Q4/Q6 MoE numerical cases pass on gfx1151.

Done when: run Q4 P8 policy, selected-MMQ-mode, generalized-comparison, runner and full
MoE numerical contracts after the coordinated migration. Run the generalized P8/non-P8 and
sums-off/on comparisons with an available Laguna artifact, then public `LLM.generate()` across
varied producer chunk sizes. Confirm intended shape/default selection, exact full state and cleanup
before retiring positive mode strings or the public sum setter. Do not delete the shared leaf
harness or silently map an explicit reference request to P8.

### R0331 — Laguna Q6 prefetch/sum comparison ownership

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `q6_wmma_prefetch_weight`, `q6_wmma_prefetch_activation`, `q6_precomputed_activation_sums`.

**Host migration complete:** Q6 prefetch/sums use the validated restoring
`q6_prefetch_diagnostic` bundle. The three setters and constructor overrides are removed;
production settings derive from resident layout and backend capability. Generalized and
planar A/B arms preserve producer/consumer selection; non-planar staging harnesses use
layout-derived defaults. Direct primitive references and historical mode labels remain.
See `worklog/entries/20261106T123709.064814Z-lhl-r0331-dictionary-callers-cee3c2.md`.

**Remaining dependency:** generalized actual-weight comparison and public selection/state/
cleanup validation need an accessible Laguna checkpoint; configured local artifacts are absent.
Host runtime/WMMA/layout/profiler checks and 13 activation/full-MoE GPU cases passed on gfx1151.

Done when: run runtime-mode, WMMA-reference, activation/layout, runner and full MoE
numerical contracts; then execute the generalized comparison and public `LLM.generate()` with an
available Laguna artifact. Confirm matching sum producer/consumer, route/default selection, exact
full state and cleanup before retiring the three public controls. Keep non-prefetch reference bodies
needed by other declared shapes and comparisons.

### R0330 — Laguna Q6 integer-WMMA reference ownership

Owner: `hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_q8_1_selected_prefill.py`.

Scope: `integer_wmma`, `wmma_hoist_activation`.

**Remaining work:** separate production specialization from explicit reference ownership across the
shared wrapper and generalized leaf before collapsing controls. Preserve packed-dot/non-planar
bodies and the numerical comparisons. Actual-weight/full-model validation shares the local Laguna
artifact resource blocker recorded in R0313–R0320.

Done when: migrate reference entry points and leaf callers together; run WMMA
reference-control, activation/layout comparison and full Q6 primitive oracles, then the
actual-weight generalized leaf and public `LLM.generate()`. Confirm default symbol, byte-layout
agreement, exact outputs and cleanup. Changed arithmetic requires its execution-profile gate;
preserve historical result readers when retiring mode labels.

### R0329 — Laguna source-F16 boundary comparison ownership

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `f16_boundary_diagnostic(...)`, `scripts/laguna_f16_boundary_ab.py`,
`hipblaslt_range_direct`.

**Comparison migration implemented:** warmup and measured runs use an owner-local
restoring diagnostic scope; the persistent setter is removed. Fused/separate-cast
arms and production defaults are unchanged. The local Laguna artifact resource blocker
in R0313–R0320 still prevents public/full-model validation; it does not disable the path.

Done when: migrate the comparison without collapsing its arms, run F16
boundary-comparison, runner and hipBLASLt contracts plus primitive BF16-boundary equality/full-model
oracles, then public `LLM.generate()` across compatible and fallback projection routes. Confirm
selected producers/casts, state equality and teardown. Keep the enabled capability and strict
unfused chain with the scoped diagnostic owner.

### R0327 / R0328 — Laguna permute/planar comparison migration

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `q6_qmicro_permute`.

**Remaining work:** retire the session/profile selectors only with these live comparison callers and
their explicit primitive/resident ownership. The Laguna model-resource dependency in R0313–R0320
prevents actual full-model/public validation; missing measurements are not a reason to disable
existing paths.

Done when: run planar-comparison, activation-comparison, resident-layout, profiler and
runner contracts plus full Q6 numerical oracles; then run both owner orders of the A/B and a public
`LLM.generate()` check with an available Laguna artifact. Record layout/consumer/default selection,
exact state and cleanup. Keep legacy/interleaved consumers and cache conversion where required, and
preserve historical result readers when removing old labels.

### R0324 / R0325 / R0326 — Laguna Q6 activation comparison migration

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `q6_compact_activation`, `q6_half_row_activation`, `q6_skip_padded_activation`,
`scripts/laguna_q6_*activation_ab.py`.

**Remaining work:** migrate constructor-level controls and numerical/A/B callers to explicit
primitive ownership together. Do not delete these distinct comparison arms or registered fallback
instantiations with the selectors. Public validation is blocked by the local Laguna model resource
described in R0313–R0320; it is not an admission restriction.

Done when: run Q6 activation-comparison, resident-layout, runner, selected-MMQ and full
Q4/Q6 MoE oracles, then exercise each repaired harness and public `LLM.generate()` with an available
Laguna artifact. Confirm matching resident/consumer layouts, selected defaults, exact outputs and
cleanup before retiring the public overrides. Preserve the enabled backend capabilities and ordinary
cache consumers needed by other quant/shape routes.

### R0323 — Laguna fused selected-SiLU pack comparison ownership

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `set_fused_selected_silu_pack(...)`, `scripts/laguna_fused_silu_pack_ab.py`.

**Host migration complete:** `fused_selected_silu_pack_diagnostic` scopes the A/B
harness's fused/unfused selection through complete-state capture and restores it before
close, including failure. The persistent setter is removed; enabled capability and strict
unfused primitives are unchanged. Validation: 198 focused host tests and both synthetic
full Q4/Q6 MoE oracle cases pass on gfx1151. See
`worklog/entries/20261106T122512.446789Z-lhl-r0323-silu-scope-d39c09.md`.

**Remaining dependency:** public compatible/fallback-shape selection, output and teardown
checks need an accessible Laguna checkpoint; configured local artifacts are absent.

Done when: migrate the A/B caller to explicit composite/primitive ownership and retain its
complete-state comparisons. Run fused-SiLU comparison, selected-MMQ and runner contracts plus
primitive and full Q4/Q6 MoE oracles; then exercise public `LLM.generate()` with compatible and
fallback shapes, confirming selected route, outputs and teardown. Keep the enabled capability and
registered strict unfused chain.

### R0322 — Laguna Q6 resident-layout comparison migration

Owner: `hipengine/runtime/laguna_moe.py`.

Scope: `q6_qmicro`, `q6_qmicro_planar`.

**Blocker:** retirement must migrate layout comparison ownership, materializer and session
construction together. The Laguna model-resource dependency in R0313–R0320 prevents the required
public-route validation, not execution.

Done when: migrate live MoE and planar A/B callers to explicit resident/consumer layout
ownership, retaining the legacy cache adapter and registered non-qmicro consumers. Run Q6
resident-layout, materialization, runner, linear-dispatch and full MoE numerical tests; then
exercise public `LLM.generate()` across short, boundary-neighbor and unrelated prompt lengths,
recording resident/consumer agreement, outputs and teardown. Preserve historical result readers and
never reinterpret legacy bytes as planar qmicro.

### R0321 — Laguna cached-attention comparison and policy migration

Owner: `hipengine/runtime/laguna_gguf_runner.py`.

Scope: `prefill_kv_preappend`, `prefill_cached_meta`, `prefill_global_qrow6`,
`prefill_dense_initial`.

**Construction and caller migration:** `LagunaCachedPrefillPolicy` resolves independent legacy
choices once; resident construction accepts that immutable policy. All three cached-meta/qrow6/
dense-initial A/B child constructors pass it explicitly, preserving unspecified backend defaults,
fixed overrides and historical result readers. Package-role substitutions remain separate.
Compatibility constructor overrides are still supported; conflicting policy plus overrides fail.

**Validation:** 235 focused host contracts pass, including explicit-policy resident construction,
KV forwarding and close. Maintained cached-preappend/source and bulk global/SWA wrap device
comparisons pass on gfx1151. See
`worklog/entries/20261106T140435.988093Z-lhl-r0321-device-b5271d.md`.

**Cache migration:** resident construction forwards policy identity into KV allocation, and cached
attention selection consumes the policy directly. Direct-cache legacy defaults remain false;
ambiguous policy plus overrides fails before runtime acquisition. Explicit-policy eviction
fallback and selector-to-device initial global/SWA output equality pass. See
`worklog/entries/20261106T141438.269623Z-lhl-r0321-device-route-6f4ad7.md`.

**Additional validation:** internal KV construction no longer duplicates resolved policy fields.
Device-selected global/SWA cached-meta fallback after eviction matches explicit primitives
(`8d32e380c`). Bulk-versus-serial partial tiles at 2, 7, 8 and 12 rows pass around SWA wrap
(`19b08b9d8`); these are primitive comparisons, not cached-policy selection for partial tiles.
Host layer routing covers 17, 127, 128, 129, 257 and 384 rows, including staged-verifier
bypass (`1eef3f733`). Device verifier prefix/cancel publication matches canonical control
K/V and span metadata for 0, 1, 3 and 7 accepted rows (`ac2bc887f`).

**Remaining work:** public selected-variant/output/state/cleanup matrix, including partial
prefill and verifier logits, before retiring compatibility inputs. Device publication checks
alone do not establish model-level verifier output parity.
Public model checks need the accessible Laguna artifact described in R0313–R0320. This dependency
does not restrict execution or disable defaults.

Done when: migrate session/cache construction and all three attention A/B callers
together, preserving primitive comparisons and historical readers. Run cached-attention, runner,
role-policy and dense-metadata contracts; then GPU global/SWA parity across partial, eviction, wrap
and verifier cases plus public `LLM.generate()` at short, boundary-neighbor and unrelated lengths.
Confirm selected variants, append ordering, state/output equality and cleanup.

### R0459 — Row-split GDN recurrence removal decision

Owner: `hipengine/generation/qwen4_exp_profiles.py`.

Scope: `hipengine/generation/qwen4_exp_profiles.py` — Row-split GDN recurrence removal decision.

Done when: Deferred removal decision: decide whether UD still needs an explicit multi-column
comparison route and whether the Q4_K_M recovery plan still needs the shared implementation. Verify
both quant bindings and user-facing execution before removing any UD-specific route.

The maintained capability decision is to keep the registered multi-column,
row-split, DPP and strict references. The composition quality decision is
closed: multi-column is the admitted production owner on layers 27-47. The local Q4_K_M files are `qwen35`/`qwen35moe`, not
`qwen4_exp`, so they cannot exercise this profile's public fallback. The
remaining check needs a Qwen4Exp Q4_K_M checkpoint: load it through
`hipengine.LLM(..., execution_profile="production")`, verify the resolved strict
fallback and actual GDN leaf, then generate and close. Do not substitute a
similarly named model or count the CPU binder test as that public execution.

### R0484 — Surya decode fallback and sparse-chunk work

Owner: `hipengine/runtime/surya.py`.

Scope: `surya_scatter_kv_f32_spans`, `tests/test_gpu_surya_kv_spans.py`.

Current: the runtime fallback is now a span-aware, separate QK/softmax/AV chain
for arbitrary positive head widths and divisible GQA ratios. The dense rocBLAS
chain remains only a diagnostic oracle. Nonidentity pages, eviction, causal and
partial contexts, empty visible sets and masked NaN payloads pass on gfx1151;
see `worklog/entries/20261106T010248.235022Z-lhl-r0484-span-fallback-cfe822.md`.
Public continuation still needs the locally absent `datalab-to/surya-ocr-2`
checkpoint; do not treat device fixtures as public generation evidence.

**Remaining contract validation:** exercise public Surya generation and continuation
with the span-aware fallback before retiring the dense diagnostic oracle.

Done when: Deferred optimization follow-up: profile sparse live spans before changing the fused producer's
full-chunk dot products. Bounding work by visibility must preserve token positions and masking;
verify with the spans GPU suite and the applicable numerical gate.

### R0488 — Surya same-process comparison failure

Owner: `scripts/surya_perf_compare.py`.

Scope: `scripts/surya_perf_compare.py --merge`, `lane_isolation`.

Done when: Deferred reproduction: the local cache lacks `datalab-to/surya-ocr-2`; the R0484 public request
failed at loading, before inference. Make the checkpoint available to `resolve_surya_path`, then run
`python3 scripts/surya_perf_compare.py --split all --runs 3 --lanes hipengine_gpu,torch_cuda` in the
HIP environment. Compare with isolated runs, find and repair the first divergent state, and require
every combined row to pass before publishing a replacement comparison. Preserve historical artifact
provenance; remove any still-applicable scoreboard isolation caveat only when the new comparison no
longer needs it.

### R0490 — Explain the Surya vision tile-shape spikes

Owner: `scripts/surya_vision_tiling_cost.py`.

Scope: `SHAPE_TILE_*`.

Done when: Deferred profiling: make the Surya checkpoint available and use `rocprofv3` from the configured
ROCm environment. Compare kernel traces for the 128-row and
512-row shapes at 4096 patches, using `rocprofv3 --kernel-trace -- python3
scripts/surya_vision_tiling_cost.py --pages page_ja.png --blocks 128,512 --reps 3 --out
/tmp/surya-4096-shapes.json`. Attribute any shape-dependent latency to the actual kernels before
changing the policy; a rocBLAS selection change is still only a hypothesis. A policy change requires
the applicable numerical gate and public Surya validation.

### R0491 — Surya mid-size and A4 vision tile investigations

Owner: `scripts/surya_vision_tiling_cost.py`.

Scope: `scripts/surya_vision_tiling_cost.py` — Surya mid-size and A4 vision tile investigations.

**Deferred experiments:** the local Surya checkpoint is missing. Once it is available, run `python3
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

Done when: Deferred optimization: make the Surya checkpoint available, then use the configured ROCm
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
policy on both sides of its limit and an unrelated size through `LLM.generate()`. Live Surya
validation also needs a locally available checkpoint; the current local cache lacks
`datalab-to/surya-ocr-2`.

### R0509 — Choose shared target/provider checkpoint memory accounting

Owner: `scripts/int8_mtp_prefix_gate.py`.

Scope: `_evict_prefix_snapshot`, `discard_prefix_checkpoint`;
`HIPENGINE_MTP2_PREFIX_CHECKPOINT_ENTRIES`.

**Current implementation:** trimming counts target and all provider device owners,
including unpaired provider records and target arena padding. Idle arena pools consume
remaining allowance; quarantine is charged but never reclaimed before retirement.
Provider host KV has a separate allowance of the same configured size; DMS target cache
snapshots consume that host allowance too. Default provider capture now uses owner
byte budgets instead of an independent entry cap. Explicit positive caps and zero-disable
remain rollback controls until same-route server parity is repaired. Implementation:
`worklog/entries/20261106T022713.106769Z-lhl-r0509-owner-cap-ae5d66.md`.
Capture/overwrite and public pressure evidence:
`worklog/entries/20261106T021942.247074Z-lhl-r0509-dms-pressure-1825e3.md`.

Public dense and DMS pressure checks exercise real 512-token reuse, speculative cycles
and zero tracked allocations after close. Fresh/resumed INT8 token differences disappear
when both paths select direct-INT8 prefill; default fresh prefill uses a transient BF16
oracle instead. This diagnostic does not change the arithmetic default or establish its
numerical quality. On gfx1100, the separate eight-request Japanese translation
mismatch traced to the grouped planar-Q6 hipBLASLt prefill projection, not to
checkpoint restore. The [scoped repair](../worklog/entries/20261121T032539.131734Z-lhl-r0509-packed-q6-prefill-2ccb11.md)
restores parity across the canonical seven- and eight-request HTTP suite. The
post-fix compact-INT8 radix gate also passed all four categories with 512-token
prefix hits, speculative cycles and matching prefix-reusing AR outputs.

Done when: decide whether to retain the explicit entry-cap and zero-disable
controls across supported backends. Before removing either control, run the
same-route server parity gate on each affected backend and preserve shared
budget pressure, overwrite, target eviction and shutdown-release coverage.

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
they do not exercise loader construction or actual inference. The local gfx1151 host lacks the
Laguna GGUF/repacked target and DFlash drafter required for actual-model validation. Keep this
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

### R0132 — Consolidate native context bounds without restoring evidence admission

Owner: `hipengine/runtime/gguf_native_spec_cycle.py`.

Scope: `native_target_context_limit`.

The resolver now replaces the dense geometry/quant allowlist with the backend's structural
feed-forward capability and the allocated session capacity. Conflicting capacity sources use the
smallest positive bound; a present nonpositive slot raises a named resource error instead of using
a stale layout. gfx1151 public dense/MoE checks at prompt lengths 73, 96 and 137 pass with native
route attribution and clean teardown; they do not establish gfx1100 behavior.

**MoE consolidation complete (gfx1100):** the recorded MoE full-logit discrepancy is localized as
EXECUTION-PROFILES §4.1 arithmetic — ownership/control exact on every surface (eager and graph,
cycle ends 8/96/128, BF16 and INT8-per-token-head KV), only bounded value drift. gfx1100 now admits
MoE by structural capability (`FFN_KINDS={"dense","moe"}`); the 95 numeric fallback no longer bounds
MoE, which is bounded by allocated capacity. Newly admitted >95 eager cases are byte-exact; INT8
eager KL max 0.0107, top-1 100%. Public `LLM.generate_detailed(speculative_mtp=True)` engages the
native verify-chain at lengths 73/95/96/128/137 with zero legacy fallback.

Done when: run native-context and native-cycle unit tests, then the native-context state/logit
gates across affected geometries, KV layouts and boundary-straddling rows. Verify public generation,
every accepted-prefix state, continuation, rollback and graph/eager route attribution before
consolidating bounds.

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

### RF-8 / R0187 — Verify Laguna dispatch after policy-owner migration

Owner: `hipengine/kernels/policy.py`.

Scope: `hipengine/kernels/hip_gfx1151/policy_laguna.py`,
`hipengine/runtime/laguna_gguf_runner.py`.

**Remaining model-backed check:** obtain a local Laguna checkpoint (absent; see R0273)
and compare public prefill/decode/MoE routes, outputs and teardown against the
alias-bound control. Policy declarations, package consumers, source readers and backend
wrapper reads now use the declared ordered owners; package policy aliases are removed.
Explicit package overrides, including `None`/`False`, still take precedence.

Done when: exercise Laguna through its public generation surface and confirm the named
attention and MoE implementations ran with unchanged outputs and resource ownership.
Static registry identity and the completed GGUF AR/MTP checks do not replace this
model-backed check. Do not add an admission gate while the checkpoint is unavailable.

### RF-9 / R0187 — Partition Laguna attention with explicit build ownership

Owner: `hipengine/kernels/hip_gfx1100/attention/laguna_kv.py`.

Scope: `hipengine/kernels/hip_gfx1100/attention/laguna_kv.py`, `laguna_kv_attention`.

**Deferred build-boundary decision:** define separate family ownership for KV write, global
attention, sliding-window attention and test-only experiments. Inventory each exported symbol,
registration, runtime caller and oracle before moving or deleting it. A body without a public Python
wrapper may still be a native helper or exported test control. Preserve registered strict fallback
chains and active negative controls; archive only genuinely unconsumed code.

Done when: preserve production names, raw-pointer and KVLiveSpans ABIs, source lineage and
exact registry mappings. Explicitly account for build-cache keys, cached-only operation, library
lifetime and graph-held symbols after any source split. Run affected family parity/lifecycle tests
and public generation with selected-symbol attribution; keep mechanical movement separate from
arithmetic or default changes.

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

### R0523-C4 — Closed: intermittent gfx1100 c4 packed-decode nondeterminism

Owner: `hipengine/kernels/hip_gfx1100/quant/gguf_t16_selected_gemv.hip`.

The gfx1100 compact Q4 gate/up kernel processes four packed rows as two independent pairs within one launch. See the [original reproduction and fix](../worklog/entries/20261119T222435.493300Z-lhl-r0523-compact-q4-c4-0854fc.md) and the [paired-row correctness and throughput checks](../worklog/entries/20261120T042222.058783Z-lhl-r0523-paired-gate-up-f4bcac.md).

Original investigation and clearing criteria:

Scope: native c4 packed AR decode (`gguf_packed_ar_server_decode`) on gfx1100,
dense Qwen3.8-27B-Q4_K_M; graph-replay state/KV ownership and GEMV split-K decode.

Found by R0387 and reproduced: the native c4 packed decode step intermittently
diverges from the c1 oracle — 2 divergences in 48 c4 runs (~4%), at different rows
and positions (request 1 pos 73: 6866 vs 3154; request 3 pos 17: 16 vs 15), so it
is a general c4 packed-step race, not a fixed slot. A 30-repeat c2 burst was
byte-clean, narrowing the race to c4. The only c2/c4 dispatch difference is the
down residual (c2 fuses col8_residual; c4 runs the col8 down plus a standalone
bf16_add). A forced-dispatch test **falsified** the down-residual attribution:
capping Q4_K residual fusion at rows 3 (all-split, rocprof-verified) still diverged
2/60 — both row 1 / decode pos 73 (context 512+73=585), a large token flip
(6866 vs 3154) indicating state corruption, not rounding drift. Kernel inspection
(col8/q4_k row-tile, bf16_add, attention/GDN reductions) found no arithmetic race;
the suspect is graph-replay state/KV ownership for row 1. Do not re-try the Q4_K
residual cap as the fix. See
[`worklog/entries/20261110T221602.442597Z-lhl-r0387-packed-step-c4-nondeterminism-15b932.md`](../worklog/entries/20261110T221602.442597Z-lhl-r0387-packed-step-c4-nondeterminism-15b932.md),
[`worklog/entries/20261110T232102.871853Z-lhl-r0523-c4-race-narrowed-4fa452.md`](../worklog/entries/20261110T232102.871853Z-lhl-r0523-c4-race-narrowed-4fa452.md),
[`worklog/entries/20261111T004304.713417Z-lhl-r0523-q4-attribution-falsified-993a7a.md`](../worklog/entries/20261111T004304.713417Z-lhl-r0523-q4-attribution-falsified-993a7a.md)
and `benchmarks/results/2026-11-10-w7900-qwen38-27b-q4km-r0387-packed-concurrency-summary.json`.

Done when: reproduce the divergence under a targeted c4 stress with state/KV
ownership tracing, attribute it to a kernel or state-movement owner (graph-replay
dependency, GEMV split-K reduction, or KV write/read race), and fix it so a
high-repeat c4 burst is byte-deterministic against the c1 oracle. Preserve the
strict c1-equality binding. Clearing command (gfx1100 ROCm environment, run
repeatedly until the race is reproduced and then shown fixed): `python
scripts/server_f1_concurrency_bench.py --engine hipengine --model
/models/gguf/Qwen3.8-27B-Q4_K_M.gguf --backend hip_gfx1100 --correctness-profile
strict --hipengine-route-expectation native --hipengine-kv-storage bf16
--concurrencies 1,4 --live-concurrency 4 --measured-runs 20 --json <out>`.

### R0531 — HIPENGINE_INKLING2_DEVICE_ROUTES opt-in

Owner: `hipengine/loading/inkling2_gguf_device.py`.

Scope: device-side Inkling 2 GGUF route selection (`laguna_sigmoid_correction_topk_f32` plus the
`inkling2_route_ids_i32` gather in `hipengine/kernels/hip_gfx1100/moe/inkling2_route_tiles.hip`)
and the `HIPENGINE_INKLING2_DEVICE_ROUTES` environment opt-in. The host top-k path stays the
default because the device selection changes decode arithmetic: over 240 consecutive expert calls
on 2026-11-24 the selected experts matched and the mix weights differed by up to 3.8e-06, and a
128-token greedy chain matched the host-route chain for 67 tokens before diverging. Scalar decode
speed is unchanged (18.08 vs 18.05 tok/s, W7900, UD-Q4_K_M artifact). Per-layer NVFP4 capability
gate falls back to the host path automatically.

Measured 2026-11-25 in [paired runs](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-decode-pairs.json)
(W7900, fast, UD-Q4_K_M, 47 prompt tokens, 128 outputs, five pairs in each order): 19.50 against
17.80 tok/s for the default path, 1.098 and 1.096 in the two orders, with 48 fewer
synchronizations per token. The 128 output IDs differ from the default's on that prompt. The
known-answer check gives the default's IDs on all 12 cases.

Done when: the flag shows a measured decode win on the W7900 (or is wired into the block-resident
traversal where the logits download is the binding constraint) and is either promoted to default
with an evidence row, or removed and this entry closed. Validation: fast-profile greedy A/B
(`LLM(..., execution_profile="fast")`) plus the per-layer device-vs-host route comparison used on
2026-11-24 (0 selection mismatches, mix delta <= 4e-06 over 240 calls). Do not remove the flag
while any caller still selects it explicitly.

Clearing command: `HIPENGINE_INKLING2_DEVICE_ROUTES=1 .venv/bin/python
scripts/inkling2_gguf_task_check.py <model> --backend hip_gfx1100 --reverse` on the W7900 (the 12
known-answer cases through `LLM.generate_detailed`, `fast` against `strict`), then the
[Execution Profiles §6](archive/EXECUTION-PROFILES-2026-12.md#6-production-numerical-gate) gate against the strict
teacher. A pass on both architectures promotes the default to `1` and the flag becomes the
rollback lever.

Gate 2026-11-25 (W7900, 672 teacher-forced rows): with the Q8-dot expert chain the device-route
path failed section 2.11 on the code category (median KL 1.36e-3, p90 4.19e-2).
`project_experts_device_routes` now runs the selected F32 kernels for gate/up and down with the
per-route scales. The same gate then measures median KL 1.1e-13, p90 1.3e-10, no row over the
damage line and top-1 of 100%, and passes every other gate. The chain costs 3.5 ms per decode
step (30.2 against 26.7 ms after 47 prompt tokens). The W7900 row passes; the gfx1151 row has not
been run. Gate command: `PYTHONPATH=. .venv/bin/python scripts/inkling2_profile_gate.py <model>
--backend hip_gfx1100 --candidate fast_resident --json <out>.json`. Rows on the W7900 at
`d79ccd5e6`: [resident decode passed](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-fast-resident.json), [decode graph passed](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-fast-graph.json), [`fast` itself
failed the code category](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-fast.json), and the [Q8-dot chain's row that was
rejected](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-fast-resident-q8-dot-rejected.json).

Default 2026-11-26: the `production` plan turns the flag on for `inkling2_gguf` on gfx1100 and
gfx1151 ([decision](archive/EXECUTION-PROFILES-2026-12.md#216-inkling-2-mini-gguf-production-plan-2026-11-26)). The
condition above is met: the [Strix Halo row](../benchmarks/results/2026-11-25-strixhalo-inkling2-mini-gguf-profile-gate-wave-attention-fast-resident.json)
at `832d43611` passes every gate with the device routes on (687 rows, median KL 1.4e-13, p90 4.1e-4,
top-1 99.71%), as the W7900 rows do. `0` is the rollback lever and stays how the gate measures the
arm without route flags. Remove the flag together with that arm, which depends on it.

### R0532 — HIPENGINE_INKLING2_RESIDENT_DECODE opt-in

Owner: `hipengine/runtime/inkling2_gguf.py`.

Scope: `_resident_block` in that file (previously uncalled) and the `width == 1` branch that
`Inkling2TextSession._forward` in `hipengine/runtime/inkling2_mini_reference.py` uses to reach it.
Since 2026-11-25 committed prompt blocks of more than one row reach the same traversal without
the flag ([entry](../worklog/entries/20261125T003544.771590Z-lhl-inkling2-mini-23a730.md)); the
flag covers only the single-token route.
The branch routes single-token greedy decode through the whole-token device-resident traversal
(attention controllers, projections, expert FFN, residual updates inside one arena; the host sees
only the final hidden row and the residual-stack blocks). Opt-in via
`HIPENGINE_INKLING2_RESIDENT_DECODE=1`; default off. Falls back to the eager path whenever capture,
undo/staging state, multi-row steps, or a missing device-route/resident capability are in play.
Non-NVFP4 expert banks (Q4_K/Q8_0/Q5_K) bounce their normalized rows through the host and reuse the
ordinary routed path; the device-route fast path covers NVFP4 banks.

Measured 2026-11-25 (W7900, UD-Q4_K_M artifact, fast profile, device routes on, 128 outputs,
three repetitions after one warmup): 36.6 tok/s after 47 prompt tokens against 17.9 for the
default path; 29.4 against 17.3 after 1,717. Three things held it at 10.3 tok/s on November 24.
Single-row projections went through rocBLAS GEMM, which answers them with a 64x64-tile Tensile
kernel at 143 µs against 12 µs for GEMV; one-row blocks now take the GEMV entry. Attention ran
the block kernel at one row, 919 µs per visit at 1,717 keys; the `decode_table_sigmoid` route
takes 160 µs and is bit-exact with it. And every request after the first in a process read
residual queries that the previous request's prompt blocks had overwritten; the known-answer
check scored 2 of 12. The queries live in the projection's residency; the check scores 9 of 12
with the default path's IDs, and teacher-forced KL against strict is 1.39e-3 mean against
1.98e-3 for the default `fast` path over 640 rows. The step is now 27.6 ms of kernels in about
2,460 launches at 1,717 keys, 33.7 ms of wall under the graph.

Paired rows later on 2026-11-25 with the selected F32 experts, 128 outputs, five pairs in each
order after 47 prompt tokens and three after the longer prompts
([47](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-decode-pairs-f32-experts-47.json), [575](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-decode-pairs-f32-experts-575.json), [2,057](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-decode-pairs-f32-experts-2057.json) tokens): 32.38 against 17.83 tok/s after 47 prompt
tokens (1.818 and 1.814 in the two orders), 29.22 against 17.68 after 575 (1.650 and 1.657) and
26.52 against 17.24 after 2,057 (1.540 and 1.538), with the default path's 128 output IDs at every
depth. The [gate row](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-fast-resident.json) passes at `d79ccd5e6`: median KL 1.1e-13 against strict, p90
1.3e-10, no row over the damage line, 744 calls matching their controls, three bit-stable repeats,
25 of 25 requests bit-identical in a reversed-order replay. With the block traversal in `fast` the
[row at `5d2bb6e03`](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-block-prefill-fast-resident.json) judges 744 rows, 72 of them prefill block ends:
median KL 1.3e-13, p90 1.2e-5, top-1 99.87%. First token on the same tree is 1.23 to 1.28 times
the [baseline's](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-block-prefill-bench.json).
On 256-row `fast` blocks the [row at `cbe01e818`](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-256-row-blocks-fast-resident.json) passes on 687 rows,
15 of them prefill block ends: median KL 1.0e-13, p90 3.5e-12, top-1 100%. The
[bench](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-256-row-blocks-bench-fast.json) on that tree brings the first token 1.26 times sooner than the 64-row
row after 575 and 2,057 prompt tokens.

Done when: the step is faster than the default path in paired runs at each of the campaign's 47,
575 and 2,057 prompt-token cells, with the production numerical gate passed; then the default
becomes `1` and the flag is the rollback lever. Both conditions hold on the W7900. The default does
not change yet: the same gate has no gfx1151 row, and a `production` plan has to say what
two-to-four-row decode runs, where the `fast` generator still selects the Q8-dot chain that failed
the envelope. If the step cannot beat the default at depth, remove the path, R0533 with it, and close
this entry. Validation: `tests/test_unit_inkling2_resident_decode.py` and the known-answer check
below; its twelve sequential requests are the regression guard for request-order state.

Clearing command: `HIPENGINE_INKLING2_DEVICE_ROUTES=1 HIPENGINE_INKLING2_RESIDENT_DECODE=1
.venv/bin/python scripts/inkling2_decode_bench.py <model> --backend hip_gfx1100 --execution-profile
fast --prompt-tokens 47 575 2057 --output-tokens 128` against the same command with the variable
unset, plus `HIPENGINE_INKLING2_DEVICE_ROUTES=1 HIPENGINE_INKLING2_RESIDENT_DECODE=1
.venv/bin/python scripts/inkling2_gguf_task_check.py <model> --backend hip_gfx1100 --reverse`
(the 12 known-answer cases through `LLM.generate_detailed`) and the production numerical gate,
`PYTHONPATH=. .venv/bin/python scripts/inkling2_profile_gate.py <model> --backend hip_gfx1100
--candidate fast_resident --json <out>.json`.
Default 2026-11-26: `production` turns the flag on where the plan is registered. Through the
public route on the W7900 at `cd3b3d69c` ([bench](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-production-default-bench.json), [strict](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-strict-bench.json)) the omitted profile decodes at 37.8, 33.1 and
29.6 tok/s after 47, 575 and 2,057 prompt tokens, where `strict` gives 14.7, 12.8 and 11.2, and its
first token comes at 0.201, 1.170 and 4.000 s against 0.798, 9.856 and 37.509 s. The 128 output
tokens equal strict's after 47 and 575 prompt tokens and differ after 2,057. What two-to-four-row
decode runs: the lockstep path through the selected F32 tiles, the strict selections; four
concurrent requests reach 22.1 tok/s in aggregate against 35.1 for one
([server row](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-serve-production.json)). A graph recorded against a session is
released when the session closes ([entry](../worklog/entries/20261125T152718.024327Z-lhl-inkling2-mini-3116a0.md)).
The flag stays as the rollback lever and for the gate's arms.

### R0533 — HIPENGINE_INKLING2_DECODE_GRAPH opt-in

Owner: `hipengine/runtime/inkling2_gguf.py`.

Scope: opt-in whole-token HIP graph capture of the resident decode traversal. `_graph_step`,
`_capture_graph`, `_record_graph` and `_replay_graph` in `hipengine/runtime/inkling2_gguf.py`,
the capture-header mode of `step_block_resident` in `hipengine/runtime/inkling2_device_attention.py`,
and the capture-time upload pinning in `hipengine/loading/inkling2_activation_transfer.py`. The
first decode
step in a session runs eager and then records the graph; later steps replay it. A device-side
tick kernel bumps a counter and rewrites every visit's (live, position) header inside the graph,
so no per-step host upload remains. Baked position-dependent constants are made safe by retiring
the graph at the log-scaling floor and by recording each visit with the whole bias extent its lag
table covers; capture-time uploads are baked in from dedicated pinned buffers; a host download
inside capture aborts capture and the step runs eager. Decode only, one session at a time, single batch.

Status 2026-11-25 (W7900, UD-Q4_K_M artifact, fast profile, device routes on): replay matches
resident eager bit for bit. Five fresh 48-token greedy runs each after a different-length warm
request, at 67 and at 1,717 prompt tokens, gave zero logit difference at every one of 47 steps
and the same IDs. Recording starts at the first decode step.

Decision from [paired runs](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-decode-pairs.json)
at 47 prompt tokens and 128 outputs, five pairs in each order, taken before the decode attention
kernel: the graph decoded at 33.21 tok/s against 17.80 for the default path (1.868 and 1.867),
one capture of 27.6 ms per request and 126 replays in 127 steps. A `HIP graph` node
costs 3.2 µs here, so fewer nodes are worth as much as the replay itself. `HIPENGINE_SUBMISSION_TRANSPORT=aql` and `pm4`
refuse the graph today: it holds about 321 memcpy nodes per step and the in-tree inspector takes
kernel nodes only; the step then runs resident eager with the same output.

Paired rows later on 2026-11-25 with the selected F32 experts (the three files named in R0532):
32.78 against 32.38 tok/s for resident eager after 47 prompt tokens (1.839 and 1.837 against the
default path), 29.36 against 29.22 after 575 (1.659 and 1.665) and 26.66 against 26.52 after 2,057
(1.545 and 1.545). One capture of 29 to 30 ms per request, 0.992 replays per token and 22 HIP calls
per token against 1,152 to 1,308 for resident eager. The [gate row](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-fast-graph.json) passes and its 672
candidate rows equal the resident row's bit for bit across two processes. The [row at
`5d2bb6e03`](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-block-prefill-fast-graph.json) with the block traversal passes on 744 rows with the
resident row's numbers. The [row at `cbe01e818`](../benchmarks/results/2026-11-25-w7900-inkling2-mini-gguf-profile-gate-256-row-blocks-fast-graph.json) on 256-row `fast` blocks
passes with the resident row's bytes. It stays at `0` for the reason `HIPENGINE_INKLING2_RESIDENT_DECODE` does.

Done when: R0532 is done, the Inkling adapter of the production numerical gate admits the path,
and the step wins at every campaign depth. Then recording becomes unconditional for resident
decode, the flag is removed, and this entry closes. If R0532's path is removed, remove this with
it.

Gate 2026-11-25 (W7900): with the selected F32 experts on the device-route path the graph passes
every gate and is the resident path bit for bit over 672 rows run in separate processes. The
gfx1151 row has not been run.

Clearing command: `PYTHONPATH=. .venv/bin/python scripts/inkling2_decode_pairs.py run <model>
--backend hip_gfx1100 --execution-profile fast --quant UD-Q4_K_M --arms default resident graph
--pairs 5 --reps 3`, `PYTHONPATH=. .venv/bin/python scripts/inkling2_profile_gate.py <model>
--backend hip_gfx1100 --candidate fast_graph --json <out>.json`, plus
`HIPENGINE_INKLING2_DEVICE_ROUTES=1 HIPENGINE_INKLING2_RESIDENT_DECODE=1
HIPENGINE_INKLING2_DECODE_GRAPH=1 .venv/bin/python scripts/inkling2_gguf_task_check.py <model>
--backend hip_gfx1100 --reverse` on the W7900 (the 12 known-answer cases through
`LLM.generate_detailed`).

Default 2026-11-26: `production` records for resident decode on gfx1100 and gfx1151; the flag is the
rollback lever and the gate's arm. The [Strix Halo row](../benchmarks/results/2026-11-25-strixhalo-inkling2-mini-gguf-profile-gate-wave-attention-fast-graph.json)
at `832d43611` passes every gate and repeats the resident row's numbers, so the graph replays the
eager visit bit for bit there too. On that host the graph is worth 1.41 to 1.46 times: 21.8 against
14.9 tok/s after 47 prompt tokens, 18.5 against 13.1 after 575, 17.3 against 11.9 after 2,057
([bench](../benchmarks/results/2026-11-25-strixhalo-inkling2-mini-gguf-wave-attention-bench-fast-graph.json)). The model still holds one
recorded graph: a session switch re-records it, and the lockstep path that serves several streams
at once does not use it. Remove the flag when no profile selects an eager resident decode.

### R0537 — Shared Qwen GGUF token-selection and finish owner

Owner: `hipengine/generation/qwen35_gguf_dflash2.py`.

Scope: `TargetControl` applies the autoregressive route's own selection and finish rules, but
reaches them as private helpers of `hipengine/generation/qwen35_gguf.py` and rebuilds the sampler
telemetry dictionary itself. A sampling field added to the autoregressive route can be missed here.

Done when: one small Qwen GGUF module owns token selection, finish details and sampler telemetry,
and both the autoregressive route and `TargetControl` call it.
**Clearing action:** move the helpers, then run `tests/test_unit_qwen35_dflash2_cycle.py`,
`tests/test_unit_sampling.py` and a sampled and a tool-call request through `hipengine serve`.

### R0538 — Verifier-published logits for DFlash2 sampling

Owner: `hipengine/speculative/dflash2_cycle.py`.

Scope: `_read_verify_logits` reads the session's shared `_verify_logits_buf` and checks only that
its argmax matches the verified token. Two distributions can share an argmax, so this does not
prove that the row belongs to the block. No stale read has been observed: nothing runs between the
verify pass and the read.

Done when: the verify result carries a logits view that is valid only for its own block, and the
cycle no longer names the session's buffer.
**Clearing action:** publish the view from `verify_qwen35_gguf_native_b2_target`, then compare
sampled tokens with autoregressive decoding at the same seed on GPU.
