---
status: current
owns: W7900 shared execution experiments, integration checks and Strix Halo handoff using Inkling 2 Mini.
---
# Shared execution: Inkling 2 Mini on W7900

Start with mainline UD-Q4_K_M and the Q8_0 DSpark draft in production. Keep the
[Strix Halo comparison](INKLING2-MINI-LOOM-OPTIMIZATION.md) separate. Share
row arithmetic and scheduling where consumers agree. Families own their
state transitions. Independent requests must never share causal history.

Use the [optimization loop](../OPTIMIZATION.md). Record a tested decision
(including a rejected mechanism) with evidence before checking an item.
Mark blockers `[~]` with a reopening condition. A diagnostic window is not
committed generation. Recalculate the budget for a 3% generation win before
using the provisional two-row milestones of 30 and 24 ms.

## A. Establish controls

- [x] Refresh ordinary, speculative, prefill-to-first-token and four-stream [baselines](../../worklog/entries/20261213T121047.336854Z-lhl-inkling2-mini-c19179.md).
- [x] Recalculate the depth-one budget: 26.23 ms to break even, 24.91 ms for 3% more throughput, including state updates.
- [x] Profile and rank remaining costs by recoverable time (see below).
- [x] Inventory reusable primitives and their consumers across families (below).
- [x] Make small-window timings and parity checks reproducible.

`OPENBLAS_NUM_THREADS=1 python -m scripts.inkling2_window_bench MODEL DRAFT`
on epyc (W7900, production, `cef85a4c7`) matched all 9,072 greedy decisions
across 18 prompts, three repetitions and widths 2–8. Median suite means in
width order: 35.13, 43.17, 51.04, 61.52, 65.74, 69.90 and 67.72 ms per
full window, including the vocabulary head. The final partial window checks
parity only. These are teacher-forced continuations, not committed tokens.

### W7900 trace priorities (4d98bc822)

`rocprofv3 --marker-trace --kernel-trace --memory-copy-trace --hip-runtime-trace`
on epyc, production, eight warmed steps each. Medians include profiler overhead.
Kernel breakdowns are means. Time outside kernels and copies includes host
work and synchronization, not just launch overhead or guaranteed savings.

1. **Remove host staging from concurrent decode first.** Four distinct public
   requests in `LLM.generate_detailed` took 154.88 ms per full step untraced.
   Traced `decode_rows` took 169.67 ms with 3,161 kernels (40.53 ms), 578 copies
   (5.99 ms) and 123.08 ms outside both. Compare independent resident rows
   against staged cursors before fusing them. Output IDs matched across runs.
2. **Reduce expert reads and dense work.** NVFP4 kernels took 20.25 ms per
   four-row step. For causal pairs after a 47-token prompt, the two largest
   NVFP4 kernels took 6.64 and 3.50 ms, the largest Q8 projection 4.44 ms.
   The pair took 38.53 ms with 2,121 kernels (27.65 ms) and eight copies
   (0.15 ms). Even the kernel sum exceeds the 24.91 ms budget. All target
   decisions matched. These were correct continuations, not rejection tests.
3. **Then revisit attention and fusion.** Pair attention took 1.92 ms. Measure
   long contexts separately before extrapolating this short-context ranking.

### Reuse boundaries

| Work | Existing implementation and consumers | Boundary |
| --- | --- | --- |
| Dense rows | `quant/gguf_k_gemv.py` registers the Q8_0 four-row tile used by Inkling target, DSpark and `runtime/hy4_weights.py`. `linear/narrow_f32_gemm.py:small_rows` accepts 1–8 rows for supported shapes. | Resolve by geometry and registry key. Retain the general projection for other widths. |
| Routing | Inkling uses `laguna_sigmoid_correction_topk_f32` and `gguf_nvfp4_selected_wmma.py:launch_route_schedule`. Hy4's `_expert_pair_map` retains original route indices and uses −1 for an unmatched partner. | Use the host pairing rule as an oracle, not as a device-to-host synchronization point. Keep each family's scale and mixing order. |
| Capture | Qwen GGUF NextN and PARO verification use `speculative/graph_stage.py:SpecGraphStageCache`. Inkling ordinary graphs name live session storage. | Reuse provider stage bindings for speculative work. Ordinary graph lifetime follows the session, not a speculative cache eviction policy. |
| Commit | `generation/qwen35_gguf_mtp2.py` uses `SpecCycleTransaction` and `SpeculativeStateJournal`. Inkling `provisional_block` already owns an undo operation. | Share cycle accounting. Keep convolution and rolling-cache restore in the family; do not journal a mutation twice. |

## B. Execute small windows

- [x] Schedule two to eight causal rows with reusable scratch (`fd0e34eec`). Device-built tiles replace the [five-row cutoff](../../worklog/entries/20261213T125719.352954Z-lhl-inkling2-mini-bf92f1.md).
- [x] Share quantized dense weights across rows. At `0f3dc18d6`, `dense_ab.py MODEL` on epyc's W7900 compared production Inkling 2 Mini UD-Q4_K_M with the same owner calling pack8 separately per row. `LLM.generate` used the Q8_0 four-row tile at every width from two through eight. It won all 42 paired first-token comparisons with matching greedy IDs. Median wall time fell from 37.28 to 34.47 ms at two rows and from 70.90 to 51.48 ms at eight (three rounds per order, 12 `generate_detailed` calls per sample, prefix cache off). The FP32 controller down and router projections still used serial fallback at widths five through seven.
- [x] Project controllers and routers over small windows. [Extending shared FP32 projections](../../worklog/entries/20261213T143345.272936Z-lhl-inkling2-mini-747404.md) to five through seven rows reduced first-token latency by 7.55–9.70% at those widths. Controller tails keep GEMM above four rows.
- [x] Test multi-query attention with causal and independent rows. On epyc’s W7900, `test_gpu_inkling2_wave_attention.py` checked both block kernels against float64 for widths 2–8 over 29 positions in a nine-slot ring. `test_gpu_inkling2_target_attention.py` checked separate resident outputs after wrap. In `test_gpu_inkling2_decode_rows.py`, two to four prompts matched isolated generation on UD-Q4_K_M, including production graph replay.
- [x] [Integrate with speculative verification](../../worklog/entries/20261213T151858.449106Z-lhl-inkling2-mini-82e0e2.md). Packed GGUF verification uses the resident traversal for two to eight rows with distinct slots. Serial verification remains faster overall and stays the default.
- [x] Integrate with concurrent serving through [independent replay](../../worklog/entries/20261213T122122.848412Z-lhl-inkling2-mini-8167a1.md). At `c4f724d58`, the same four-stream HTTP protocol on epyc’s W7900 (production UD-Q4_K_M) delivered a median 48.69 tok/s across three fresh servers. All streams matched serial text and IDs. Both manifest hashes changed since the earlier control, but all three current servers resolved the same production plan. For four distinct prompts, `integrated.py` measured 3.902 → 2.041 s and 3.904 → 2.039 s in reverse, with matching IDs and 19 full steps replaying all four graphs per run. This does not share weights across requests.

## C. Reuse expert weights

- [x] [Group routes on device](../../worklog/entries/20261213T131125.892130Z-lhl-inkling2-mini-fb4be6.md) with one record per selection and a device count.
- [x] Reuse duplicate expert weights across up to four selections per tile. Gate and down projections share the schedule. The ordered mix matched independent rows.
- [x] Evaluate small-row NVFP4, Q8_0 and Q5_K execution separately (below).
- [x] Fuse gate and up projections with activation. [Short NVFP4 blocks](../../worklog/entries/20261213T124735.418153Z-lhl-inkling2-mini-56b79f.md) scored two rows in 33.55 ms and three in 40.91 ms. The two-row target still exceeds the budget.
- [x] [Fuse NVFP4 down projection and weighted accumulation](../../worklog/entries/20261213T133803.598838Z-lhl-inkling2-mini-fc0d3f.md) for one token and eight routes. Decode gained 3.11–4.68% in paired W7900 runs. Multi-row windows retain grouped projection and a separate mix.
- [x] Compare packed layouts and register reuse. Keep native NVFP4 blocks and eight outputs per wave for the wide grouped down projection. Separating scales did not reduce median request time. Four outputs saved less than 1% overall and lost in one order at eight rows. See `layout_public.py` in [Experiments](../../benchmarks/EXPERIMENTS.md).

### Expert projections at `40a0d2e4f`

Keep grouping for all three formats. On epyc's W7900, the grouped median
beat individual routes for every width from two through eight in both orders.
The only loss in 168 pairs was one two-row Q5_K gate (481.13 → 482.91 µs).
All 84 output comparisons were bit-exact. The clean production profile passed
all six checks in `scripts/inkling2_profile_gate.py` with 9/12 tasks correct
and no regressions, matching `2614a1a8d`.

| Projection | Two rows, individual → grouped (µs) | Eight rows (µs) |
| --- | --- | --- |
| NVFP4 gate/up | 196.59 → 131.95 | 699.76 → 357.03 |
| NVFP4 down | 114.10 → 76.94 | 337.78 → 160.24 |
| Q5_K gate/up | 496.89 → 463.16 | 2069.68 → 1212.35 |
| Q8_0 down | 136.41 → 108.53 | 574.10 → 289.62 |

`PYTHONPATH=. OPENBLAS_NUM_THREADS=1 .venv/bin/python /tmp/shared-exec.iE4wKu4s/formats.py MODEL`
sampled the first three distinct banks per projection during `LLM.generate`
on mainline UD-Q4_K_M. Each cell takes the median across banks and orders
of five-batch medians (40 launches per HIP event interval). These repeated
kernel timings exclude schedule construction and input replication. Use the
[paired public measurements](../../worklog/entries/20261213T131125.892130Z-lhl-inkling2-mini-fb4be6.md)
for request latency.

## D. Reduce kernel boundaries

On epyc’s W7900, clean revisions `ff1a9e09f` and `302eeb7cb` each passed all six checks in
`scripts/inkling2_profile_gate.py MODEL --backend hip_gfx1100 --candidate production --json REPORT`.
Both profiles scored 9/12 with no task regressions on either revision. For the same UD-Q4_K_M file,
`scripts/quality_gate.py --model MODEL --backend hip_gfx1100 --output REPORT`
resolved `gguf_inkling2` automatically. Production and strict used different
plans. Mean production minus strict negative log likelihood was −0.00000176
across 4,030 gold tokens. Both scored 16 on retrieval at 8,192 and 16,384
tokens. All three production runs agreed.

- [x] Fuse residual, normalization and controller preparation. Keep the existing residual update, grouped input norms and fused controller projections. At `3429878c0`, `prep_stream.py MODEL` used `scripts/inkling2_decode_bench.py` on epyc’s W7900 (production UD-Q4_K_M, 128 outputs, three pairs per order). Against disabling those three operations together, median decode rose 25.07–25.35% at 47 prompt tokens, 20.50–20.56% at 575 and 17.49–17.61% at 2,057. All 18 pairs improved with identical IDs and at least 126 graph replays per run. All 57 residual and controller GPU tests passed. These are combined gains over the unfused control, not a new speedup.
- [x] Fuse attention preparation, convolution and KV updates. [Committed decode](../../worklog/entries/20261213T154202.277102Z-lhl-inkling2-mini-0434fd.md) improved W7900 throughput in all 18 pairs with identical IDs. Provisional rows retain separate rollback-aware operations.
- [x] Fuse output projection and downstream preparation. [Q8_0 projection and static convolution](../../worklog/entries/20261213T162635.251975Z-lhl-inkling2-mini-bf4768.md) improved all 18 W7900 pairs with identical IDs. The residual reduction still needs the whole row.
- [x] Evaluate persistent kernel groups. Keep the current NVFP4 decode gate/up kernel. [Persistent groups](../../benchmarks/EXPERIMENTS.md) reused the activation across output columns but reduced median paired throughput by 3.424% on the W7900.
- [x] Evaluate device-driven execution schedules. Keep device routing and grouped scheduling for eligible prompt blocks. On epyc’s W7900 at `e09fa78d0`, `schedule_ab.py MODEL` used production `stream_detailed` on UD-Q4_K_M, eight greedy outputs, three warmed pairs per order. Against the host-routed fallback, median first-token latency fell 30.22–32.59% at 192 tokens, 44.69–45.60% at 575 and 43.04–43.06% at 2,057. All IDs matched. These gains include avoiding host staging. The device built 48, 48 and 96 schedules respectively. Neither arm used device scheduling at 191 tokens, where both took over 500 ms versus under 200 ms at 192 with device scheduling. Phase G lowers the resident threshold.
- [x] Fuse vocabulary projection and token selection. Keep separate kernels. [Guarded top-two selection inside Q8 projection](../../benchmarks/EXPERIMENTS.md) matched output IDs but reduced median paired throughput by 0.157% on the W7900.

## E. Commit provisional state

- [x] Extend existing speculative transaction ownership. [Shared prefix decisions](../../worklog/entries/20261213T144208.054754Z-lhl-inkling2-mini-92a744.md) give the packed target one absolute rollback boundary. Inkling still owns its physical undo records. GGUF DSpark remains serial.
- [x] [Stage provisional KV](../../worklog/entries/20261213T144931.983942Z-lhl-inkling2-mini-94cf40.md) without full-cache copies. Save only overwritten live slots. Repeated slots and chunked reductions keep serial undo.
- [x] [Commit or restore exact convolution history](../../worklog/entries/20261213T145728.537716Z-lhl-inkling2-mini-93b5dd.md). Provisional K/V blocks now snapshot each history once and replay accepted rows only on partial rollback. In-place static convolution retains its per-row undo.
- [x] Track position and acceptance on device. The [shared DFlash acceptance kernel](../../benchmarks/EXPERIMENTS.md) returned the correct committed position and context length on all 312 paired blocks. Keep the host decision while top IDs and rollback are host-owned. Timings reversed with execution order at both depths. This test did not move physical commit to the GPU.
- [x] [Test rejection, partial acceptance, wrap and cancellation](../../worklog/entries/20261213T150816.724042Z-lhl-inkling2-mini-350cc6.md). Changing the rejected suffix at fixed width preserved continuation logits. Eager blocks now use fresh position headers after graph replay.

## F. Keep DSpark on device

- [x] Consume resident target features. Serial DSpark borrows three visit rows during replay and uploads the final normalized row. Eager capture and prompt blocks retain the host path.
- [x] Mix and normalize features on device. [Replay feature mixing](../../worklog/entries/20261213T191757.294135Z-lhl-inkling2-mini-793a29.md) reduced median time across 18 prompts from 12.431 to 12.308 seconds on W7900. All proposals and generated IDs matched.
- [x] Keep draft attention and residual arithmetic resident. [The resident transformer](../../worklog/entries/20261213T192807.001697Z-lhl-inkling2-mini-b0d7cc.md) cut median depth-one DSpark suite time by 5.78% on W7900. Outputs and acceptance matched at depths one, two and seven.
- [x] Keep the recurrent head and vocabulary selection resident. [Single proposals](../../worklog/entries/20261213T193333.106897Z-lhl-inkling2-mini-6f6594.md) skip the unused state update. [Longer chains](../../worklog/entries/20261213T194110.618424Z-lhl-inkling2-mini-1bcd05.md) reduced median DSpark time by 9.83% at depth two and 18.03% at depth seven. The host supplies the next token embedding and reviews close scores.
- [x] Accept and commit on device: **reject this route for the current verifier**. The phase E kernel updated the logical cursor only. Keep `Inkling2UndoJournal.finish` responsible for physical rollback, including overwritten slots and convolution history. [Measured cost breakdown](../../benchmarks/EXPERIMENTS.md): even subtracting all snapshot, acceptance and finish time at the best fixed depth leaves an estimated 8.12–8.38 ms per window to save for a 3% win. Reopen physical device commit with a faster target traversal and device-owned target IDs. No device rollback implementation shipped.
- [x] Evaluate adaptive depth against observed costs and acceptance. [Align packed prompt scoring with serial DSpark](../../worklog/entries/20261213T190024.663127Z-lhl-inkling2-mini-86c878.md). Reject adaptive depth: 14.527 and 14.370 seconds versus 10.531 and 10.465 for ordinary generation, with identical IDs.

## G. Improve prefill and concurrent throughput

[Resident prompt scheduling](../../worklog/entries/20261213T171458.018080Z-lhl-inkling2-mini-5ad2b6.md) now uses grouped expert kernels from nine rows. On the W7900 this cut time to first text by 31.72–32.02% at 47 tokens and 53.25–54.53% at 191. The host grouping threshold stays at 192. This changes dispatch, not matrix tile geometry.

On clean `d11fc124a`, the same W7900 profile and quality commands as in phase D passed. Both plans scored 9/12 on tasks and 16 on retrieval. Across 4,030 gold tokens the mean production minus strict negative log likelihood was −0.00005754. Top choices agreed 99.98% of the time, and three production runs agreed exactly.

- [x] Size matrix tiles to available resources. Keep eight waves per 256-column grouped expert tile. [Four waves per 128 columns](../../benchmarks/EXPERIMENTS.md) covered the same 64 rows but increased median paired time to first text by 0.77% on the W7900.
- [x] Evaluate persistent grouped expert execution. Keep one workgroup per tile. [Looping over live groups](../../benchmarks/EXPERIMENTS.md) increased median paired time to first text by 2.12% on the W7900.
- [x] Fuse matrix input preparation. Keep activation and FP16 conversion separate. The [fused prototype](../../benchmarks/EXPERIMENTS.md) matched both FP16 parts, but the latency result changed direction with execution order at three of five prompt lengths.
- [x] Improve long-context attention. [Parallel value reduction](../../worklog/entries/20261213T180535.162942Z-lhl-inkling2-mini-bae260.md) saved 5.335–5.379 ms per token at 2,057 prompt tokens on epyc’s W7900. All 18 pairs matched IDs. On clean `8d22902ad`, the phase D commands passed all six profile checks and all five quality checks. Both profiles scored 9/12 on tasks and 16/16 on retrieval. Production minus strict mean negative log likelihood was −0.00005754 nats per token across 4,030 gold tokens. Three production runs agreed exactly.
- [x] Reuse weights across requests. [Share the Q8 vocabulary head](../../worklog/entries/20261213T184602.235045Z-lhl-inkling2-mini-4a88c5.md) after independent graph replay. Four-request wall time fell by a median 3.054% across six pairs with matching IDs.
- [x] Optimize four-stream throughput and per-request latency. [Independent graph replay](../../worklog/entries/20261213T122122.848412Z-lhl-inkling2-mini-8167a1.md) raised HTTP throughput from 24.55 to 46.80 tok/s. Use it as the control for cross-request weight reuse.

## H. Validate and hand off

- [x] Run production operator and model-quality gates. The [NVFP4 operator](../../worklog/entries/20261213T133803.598838Z-lhl-inkling2-mini-fc0d3f.md) passed its float64 and bitwise checks. `scripts/inkling2_profile_gate.py` passed all six checks at `15b7f9e73` (9/12 tasks in each profile, no regressions). At `908eba9bc`, `scripts/quality_gate.py --model MODEL --backend hip_gfx1100 --output REPORT` on epyc's W7900 scored 4,030 gold tokens across 14 items for mainline UD-Q4_K_M. Production minus strict mean negative log-likelihood was −0.00000176 nats/token. Every category passed, both profiles retrieved 16/16 answers, and all three production runs gave identical finite logits. Rerun after arithmetic changes.
- [x] Confirm public generation and serving dispatch. [Final W7900 checks](../../worklog/entries/20261213T202324.007716Z-lhl-inkling2-mini-25efe3.md) on `6e288b0dc` measured 55.00, 51.02 and 48.91 tok/s after 47, 575 and 2,057 prompt tokens. Four HTTP streams delivered 52.41 tok/s in aggregate with serial IDs and text. Production did not fall back to strict. Ordinary generation beat serial and packed DSpark across the 18-prompt suite in both orders.
- [x] Run regression tests for shared consumers. On clean `97c4c6572`, `OPENBLAS_NUM_THREADS=1 uv run pytest --durations=2` passed 29,565 tests with 117 skips and seven warnings. The phase D commands passed all six profile checks and all five quality checks on epyc’s W7900. Production did not fall back to strict. All 25 public requests matched their captured chains and reversed scheduling preserved logits. Both profiles scored 9/12 on tasks and 16/16 on retrieval. Mean production minus strict negative log likelihood was −0.00005754 across 4,030 gold tokens. Three production runs agreed exactly.
- [x] Update [architecture](../ARCHITECTURE.md) and the [GGUF implementation plan](INKLING2-MINI-GGUF-EXECUTION.md). The W7900 baseline in phase A predates the final generation and verification measurements above.
- [x] Pushed the validated changes through `60f9135ef` to `origin/inkling2-mini` by fast-forward. The branch already contained `origin/main` at `86bca50bb`.
- [x] Document the [Strix Halo handoff](INKLING2-MINI-LOOM-OPTIMIZATION.md#resume-on-strix-halo-2026-12-14). No Strix run was part of this campaign. On an idle `gfx1151`, repeat the dispatch and bandwidth probes and quality gates. Compare ordinary generation with pinned Loom UD-Q4_K_XL at 47/128 and 575/128 first, five warmed pairs per order. Keep mainline UD-Q4_K_M comparisons with Gufo and llama.cpp separate.
