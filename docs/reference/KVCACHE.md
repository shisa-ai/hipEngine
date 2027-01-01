---
status: current
owns: KV cache ABI, policy notes, quantization path, and long-context considerations.
---
# KV Cache — Architecture, Capacity, and Accuracy Report

> **Reading the campaign results.** The August 2026 status and the K1
> comparisons below describe those builds. Historical KL and top-1 limits
> do not decide support or promotion. Use [current checks](../EXECUTION-PROFILES.md#4-the-production-quality-gate)
> for new arithmetic. File hashes identify evidence, not eligibility.

_August 2026: K1 dense per-token/per-head INT8 K/V is implemented, but support is
model- and runtime-gated. Qwen3.6 W4-PARO still fails its final 128K/16 quality
gate, and dense Qwen3.6-27B pure FP32-scale INT8 fails the complete 512/8 suite.
The exact Qwen3.8-27B `Q4_K_M` file is a measured quality exception. Its pure
FP32-scale route uses layer-outer exact prefill with one reusable BF16 K/V
oracle pair, passes complete 512/8 and 4K/16 plus bounded `mixed_v1` 129K/16,
and lowers the matched 32K-capacity tracked peak `17.920 -> 17.330 GiB` while
running eager AR decode `6.50%` above BF16 graph. Guard-free page-aligned probes
on an idle 24-GiB XTX place the one-request physical c1 ceiling at **129,024
tokens (126K, 504 pages)**: peak/headroom is `23.962624/0.021751 GiB`; the next
256-token page stalls startup beyond 600 seconds and 130,048 tokens OOMs. Four
different natural 112K requests remain the strongest repeated row at
`23.322876/0.661499 GiB`. On W7900, c1 reaches the model-native 256K limit at
`29.441/15.543 GiB`. Do not transfer either c1 number to c>1: current packed
short-context INT8 adds a BF16 mirror and is not a compact-INT8 capacity route.
W7900 c2/c4/c8 pass 8K/request but all reject 8.25K in resident preparation;
the non-streaming soak's HTTP coalescer submitted c4 as c2+c2 and offered c8 as
c1+c3+c4. Its `/ready` `continuous_decode=false` field was a hardcoded
telemetry default, not an engine-capability verdict. A separate W7900 512/24
controlled-SSE gate qualifies short mirrored-INT8 live admission/reclaim with
occupancy `0->1->4->3->2->1->0`, 4/4 exact rows, and zero final ownership. Long
pure INT8 still needs the unverified-long gate, graph capture rejects it, and
exact natural B3 MTP is only `0.6423x` true
AR. BF16 remains supported/default. K2 compact DMS remains planned. Last
updated: 2026-08-17._

This document is the source of truth for hipEngine K/V storage formats,
`KVLiveSpans`, capacity, and fidelity. The active shared-arena ownership,
admission, prefix-cache lifecycle, and DMS scheduler integration design is
[`CONCURRENCY2.md`](CONCURRENCY2.md). This document supersedes the June 24
interpretation that the old Qwen3.5 short E2E fixture made 256K INT8 a
correctness-passing product route. That fixture remains useful kernel bring-up
evidence; current Qwen3.6 long-context evidence controls the support decision.

Generation-2 C2-3 now provides a format-neutral `GlobalKVPoolSet` with stable
arbitrary-page pointer tables, explicit page states, typed growth credits,
COW/in-flight protection, and one dense lifecycle shared by BF16 and an
artifact-qualified no-mirror INT8 composition. `DenseKVResidentRunnerAdapter`
requires kernels to consume the backend's generation-checked `KVBatchView`; it
does not silently fall back to request-private base pointers. C2-6 additionally
provides `GlobalDeviceKVPool` for resident plugins: the gfx1100 Qwen3.6 GGUF BF16
package now allocates one stable load-time arena plus per-layer/per-plane pointer
tables, publishes `global-arbitrary-pages:g1`, and leases arbitrary free global
page IDs. The old GGUF chunk allocator remains an explicit numerical and
peer-package compatibility path as tracked in `REFACTOR.md`.

C2-4 integrates that pool with generation-checked backend radix snapshots.
Only complete immutable pages are indexed; every key includes model, revision,
adapter, hardware/model/weight quant, backend/layout/artifact, RoPE, multimodal,
and prompt-token identity. Cache ownership survives source-request reclaim but
is bounded by global/per-tenant page quotas, TTL, LRU, and cache-first pressure
eviction. Overlapping snapshots count each physical page once in the resource
ledger. Hits attach shared pages and advance only the generic prefill cursor;
incompatible/stale handles miss or fail closed. Sampled requests reuse prefixes
like greedy ones; see `QWEN-GGUF-RUNTIME.md` for the seed contract. The default remains unchanged pending C2-6
p256+s1 and 2K/8K hardware correctness/economics on both gfx11 targets.

C2-6 is no longer blocked at the gfx1100 short-request adapter boundary. The
W7900 exact-file Qwen3.6-35B-A3B BF16-KV global-pool route is exact at p128/d8
for logical c1/c2/c4/c8/c17/c32 and exact under c17 live refill. After the
2026-08-17 shared-slot c4/c8 promotion (registered physical widths `(1, 2, 4, 8)`),
matched exact c8 aggregate HTTP wall improves **+59.27%** over serial c1 (was
+29.68% at the c2 cap), c4/c8/c17/c32 short-request rows are +16.6–+29.7% over
the c2 cap, all byte-exact, and p512/d128 c8 reaches ~0.973x the old design,
while final active/refcounted/pinned ownership is zero. Actual
c2 1K/4K/16K/32K/64K, mixed 1K/4K/32K, isolated pressure, and changed-page graph
replay also pass; the fixed pool drains exactly. C2-6 product closure remains
blocked because the canonical tuning/load/40-request-overload/soak campaign
repeatedly triggers a ROCm page fault during high-count oracle ownership before
measured load. gfx1151 and external gates remain unavailable/unrun. See
[`short global/native`](../../benchmarks/results/2026-08-16-concurrency2-c2-6-w7900-global-native-accepted.json)
and [`long/load blocked`](../../benchmarks/results/2026-08-17-concurrency2-c2-6-w7900-long-load-blocked.json).

## Laguna prefill append ordering

The gfx1100 package's bounded role maps are the supported declaration format
for append-before-attention policy. `allocate_laguna_kv_cache` resolves them
once into `prefill_preappend_role_scoped` and
`prefill_preappend_role_variants`; cache consumers read that resolved pair.
`LAGUNA_PREFILL_PREAPPEND_ROLE_VARIANTS` declares the SWA role, while
`LAGUNA_PREFILL_DENSE_INITIAL_PREAPPEND_ROLE_VARIANTS` declares global and SWA
roles and overrides the base map on their shared SWA role.

When both maps are absent, the primitive bounds control append ordering.
A present empty map enables role scoping but admits no role. Explicit global
and SWA variants independently suppress their respective preappend roles,
including requests that name the package default. The separate
`LAGUNA_SWA_PREFILL_ROLE_VARIANTS` substitution instead compares the resolved
variant, so it can still apply to an explicitly named default.

Scoped roles require complete 128-row tiles at starts 0/128/256/384 and their
declared head counts and capacities. Dense-initial variants additionally
require valid dense metadata. Shape, registration, wrap and partial-tile misses
keep the primitive attend-then-append chain. Score-replay variants borrow
caller-owned scratch; without it the cached fixed512/global or cached SWA
variant runs on the same append-before-attention route. The maps allocate
neither another weight payload nor a workspace.

## Executive decision

| Question | Answer |
| --- | --- |
| Does 256K INT8 physically fit below 24 GiB tracked memory? | **Yes.** Final clean tracked peak is `22.971 GiB`, leaving `1.029 GiB`; sampled HIP peak is `21.041 GiB`. |
| Is retained storage genuinely INT8 without a persistent BF16 K/V shadow? | **Yes.** Payload is `2,686,976,000` bytes plus `20,992,000` FP16-scale bytes across ten full-attention layers; audits found no BF16 shadow. |
| Did Qwen3.6 PARO INT8 meet the old fidelity thresholds? | **No.** Matched 128K/16 mean/max KL was `0.85128/4.97382`, top-1 was `41.18%`. These are drift diagnostics. |
| Did clipping, groupwise scales, mixed K/V precision, BF16 layers/heads, or sink/recent residuals solve it? | **No.** Some pass at 512; none pass both gates at 4K within the memory budget. |
| Does high KL change a bounded functional answer? | **Sometimes.** At 4K, INT8 flips one of two BF16-qualified restricted-choice tasks; at 32K it retains all three qualified tasks. Evidence is partial, not broad quality validation. |
| Does llama.cpp Q8_0 establish representative eight-bit fidelity? | **No.** It passes repeated-token 128K/16, but exact mixed 4K/16 rejects at `0.07565/1.26009` mean/max KL and `94.12%` top-1. Prompt content dominates the former comparison. |
| Can dense Qwen3.6-27B run native INT8 decode? | **Yes, diagnostically.** The 24Q/4KV/head-256 split-K specialization is CPU-reference gated and appears in `rocprofv3` at `73,321 ns`. |
| Does pure Qwen3.6-27B INT8 pass quality? | **No.** FP32 scales improve numerical fidelity, and the 4K/16 suite passes, but the required 512/8 suite fails `mixed_ja_en_translate` at `77.78%` top-1. |
| Does mixed BF16/INT8 solve Qwen3.6-27B? | **Quality only, not product constraints.** A selected 9-BF16/7-INT8 layer map passes complete 512/8 and 4K/16 suites plus bounded mixed 8K/16K/32K rows. It raises 32K tracked peak by `0.448 GiB`, projects `7 GiB` of prefill oracles at 256K, cannot use the supported graph route safely, and executes `10.52%` slower than BF16 graph decode. |
| What is the Qwen3.8 BF16 server roof on 24 GiB? | **52K observed, 32K operational.** With a pre-sized 208-page pool, 53,246 prompt IDs + one output + one reserved slot return HTTP 200 at 53,248 total tokens, but leave only `0.025 GiB`; the next 1K boundary fails. The default 32K row leaves `2.115 GiB` and remains the reliable BF16 setting. |
| Does pure Qwen3.8-27B INT8 pass quality? | **Yes, on the measured frontier.** Pure FP32-scale INT8 passes complete 512/8 and 4K/16 suites plus bounded W7900 `mixed_v1` 129,024/16 with mean/max KL `0.0000104/0.0001354`, 100% top-1, finite logits, all 16 full-attention layers INT8, and no BF16 mirror. The 129K row is one bounded prompt, not a complete long-context category suite. |
| Does bounded Qwen3.8 INT8 save memory? | **Yes for long c1.** Layer-outer exact prefill reuses one oracle pair instead of 16, lowering the 32K-capacity tracked peak `18.943 -> 17.330 GiB` versus the old INT8 route and `17.920 -> 17.330 GiB` versus BF16. The 129K quality row retains `4,302,438,400` INT8-KV-plus-scale bytes with zero BF16 mirror. Short c>N remains mirrored and memory-negative. |
| What is the explicit Qwen3.8 INT8 server roof on 24 GiB? | **126K is the measured one-request physical ceiling; 112K is the strongest repeated natural soak.** The 129,024-token row passes at `23.962624/0.021751 GiB` peak/headroom. The next 256-token page stalls startup beyond 600 seconds; 130,048 tokens returns HIP OOM. Four 112K natural requests pass at `23.322876/0.661499 GiB` with exact accounting and zero leaked ownership. |
| What actually worked and failed at c2/c4/c8? | **On XTX, c2 works through 6K/request and 8K fails 0/2 with HTTP-500 HIP OOM; physical c4 works through 1.5K/request and offered c8 through 2K/request, with no tested XTX c4/c8 failure. On W7900, all c2/c4/c8 widths pass 8K and all reject 8.25K with resident-prepare `NotImplementedError`.** The non-streaming W7900 soak's HTTP groups were c2, c2+c2, and c1+c3+c4. A separate 512/24 SSE gate proves c1-decode admission into c4, exact occupancy-adaptive decode, and reclaim. These short routes retain a BF16 mirror (`25,296,896` bytes/page versus `8,519,680` for no-mirror long c1), so they still do not prove compact-INT8 memory savings. |
| Did a recent-token BF16 tail solve 27B? | **No.** The earlier host screen favored pure INT8 over recent 4K/8K BF16 tails, and the native result identifies non-monotonic layer interactions instead. Do not add two-arena temporal storage. |
| Product status | BF16 remains supported/default. Qwen3.6 pure INT8 is quality-rejected. Qwen3.8 pure FP32-scale INT8 is qualified as an explicit single-request AR capacity route behind the unverified-long gate; short mirrored controlled SSE now passes basic admission/reclaim, but cancellation, elastic-pool, overload, compact c>N, graph, and MTP promotion gates remain open. |

The retained implementation and memory reduction are still valuable. The
product boundary is simply explicit: **capacity evidence is not quality
evidence**.

## Qwen3.8-27B quality frontier

The August 15 exact-file screen first bracketed the supported BF16 baseline.
The default 128-page server pool completes 32K at `21.869 GiB` whole-device peak
with `2.115 GiB` headroom. Its next contiguous request crosses a duplicate-
backing cliff: 33,024 tokens still complete, but peak rises to `23.953 GiB` with
only `0.031 GiB` free. Pre-sizing the existing pool to the request capacity
removes that duplication and establishes an observed physical roof of 53,248
tokens at `23.959 GiB` peak (`0.025 GiB` free); 54,272 tokens abort with
`HSA_STATUS_ERROR_OUT_OF_RESOURCES`, as do 54K, 56K, 63K, and 64K controls. The
52K pass is a ceiling diagnostic, not a reliability recommendation. Compact
evidence: [`Qwen3.8 BF16 context roof`](../../benchmarks/results/2026-08-15-qwen38-27b-xtx-bf16-context-roof.json).

The same exact-file screen reused the native 24Q/4KV/head-256 consumer but reran
INT8 quality rather than transferring Qwen3.6's rejection. Qwen3.8 behaves
materially differently despite sharing the same geometry:

1. **Pure FP32-scale INT8 passes the measured quality ladder.** With all 16
   full-attention layers retained as per-token/head INT8, zero BF16 mirror, and
   a 32,786-token allocation, the complete 512/8 and 4K/16 suites pass at
   mean/max KL `0.000113/0.002293` and `0.000146/0.014308`; minimum-prompt top-1
   is `100%/94.12%`. Bounded `mixed_v1` 32K/16 also passes at mean/max KL
   `0.003177/0.036849` and 100% top-1; bounded-lifetime rows extend that prompt
   to 64K/16 at `0.000033/0.000416` and to 129,024/16 at
   `0.0000104/0.0001354`, both with 100% top-1. The longest row is an explicit
   one-prompt W7900 control, not the complete category suite.
2. **Tail-four Hadamard is an even lower-error control.** BF16 full-attention
   indices `0..11` plus Hadamard-group32 INT8 indices `12..15` pass the same
   complete short/medium suites and bounded 32K row. Mean/max KL is
   `0.000019/0.000387` at 512, `0.000024/0.001084` at 4K, and
   `0.000021/0.000361` at bounded 32K, with 100% minimum-prompt top-1.
3. **The first lifetime was memory-negative at request high water.** At the
   rounded 33,024-position allocation, pure INT8 reduced live ownership by
   `0.992065 GiB`, but 16 full-length BF16 prefill-oracle pairs added
   `2.015625 GiB`, so tracked peak rose `1.023560 GiB`. Tail-four saved
   `0.236206 GiB` live but four oracles raised peak `0.267700 GiB`. The direct
   no-oracle Hadamard shortcut was non-finite and remains rejected.
4. **Bounded exact prefill fixes that ownership.** A geometry/policy byte
   planner selects the existing layer-outer schedule only when full-prompt
   hidden ownership plus one reusable BF16 K/V oracle pair is smaller than the
   old chunk-outer/per-layer-oracle route. At 33,024 positions, the modeled and
   measured peak saving is exactly `1.613554 GiB`; tracked peak becomes
   `17.330 GiB`, `0.590 GiB` below matched BF16. The route retains all 16
   full-attention layers as INT8 with FP32 per-token/head scales and no BF16
   mirror. BF16, short mirrored INT8, and memory-negative hybrids keep their
   prior schedule.
5. **Fixed-shape AR is non-regressive against the supported route.** On the RX
   7900 XTX at 32K capacity, matched BF16 graph is `979.118/31.701 tok/s`
   prefill/decode and bounded INT8 eager is `978.626/33.761`:
   `-0.050%/+6.499%`. Prefill sample ranges overlap, final IDs are identical,
   and tracked peak/current ownership falls `0.590/0.716 GiB`.
6. **Dedicated XTX c1 closes at 126K by actual execution.** Pre-sized pure-INT8
   pools first completed repeated-token 64K/96K/112K rows at peaks/headroom of
   `20.564/3.420`, `22.414/1.570`, and `23.322/0.662 GiB`. A natural soak then
   completed four different 112K requests with exact generated-ID/shape
   accounting and zero leaked ownership. Guard-free page-aligned probes extend
   the one-request physical ceiling to **129,024 total tokens (126K, 504
   pages)** at `23.962624/0.021751 GiB`; 129,280 tokens, the next page, stalls
   raw warmup beyond 600 seconds, and 130,048 tokens returns HIP OOM. Thus 126K
   is the measured physical ceiling while 112K is the strongest repeated
   natural server row. On W7900, c1 reaches the model-native 262,144-token limit
   at `29.441/15.543 GiB` peak/headroom with clean teardown.
7. **Current c>1 INT8 is mirrored and memory-negative; the measured blocking
   protocol is queue-coalesced.** At contexts through 8K, packed
   AR retains BF16 K/V beside INT8 to preserve its exact fallback. The measured
   page grows `8,519,680 -> 25,296,896` bytes. On XTX, c2 passes every tested row
   through 6,144/request, then 8,192 fails 0/2 with HTTP-500 HIP OOM; physical
   c4 passes 1,536/request and offered c8 passes 2,048/request with no measured
   XTX c4/c8 failure. On W7900, c2/c4/c8 all pass 8,192/request with
   `19.326/14.301/14.277 GiB` headroom, then all reject 8,448 in
   `resident_prepare` because direct no-mirror packed INT8 is unsupported. The
   observed non-streaming HTTP groups are c2, c2+c2, and c1+c3+c4. Headroom is
   risk data and does not overwrite actual execution. None of these mirrored
   c>1 rows is an INT8 memory-saving claim; their static HTTP grouping also is
   not the continuous-batching evidence.
8. **Short mirrored continuous admission/reclaim passes; compact c>N,
   cancellation, transport, and MTP remain.** The GGUF `SubmitPollTextGenerator`
   owns a resident runner with request admission, chunked prefill/decode
   scheduling, compaction, reclaim, and dynamic device-KV allocation. A separate
   W7900 512/24 controlled-SSE gate observed c1 decoding before three arrivals,
   occupancy `0->1->4->3->2->1->0`, 4/4 exact rows, admitted/reclaimed deltas
   `4/4`, and zero final ownership. `/ready` and Prometheus now derive the true
   capability from the engine. Cancellation, default elastic-pool behavior, and
   overload rejection are still untested. Packed AR also fails closed above the
   mirror boundary because direct no-mirror INT8 is not admitted.
   Pure-INT8 graph capture likewise rejects all but BF16 and tail-four layouts.
   The full natural25 B3 suite is transaction-exact with matching GPU/CPU
   acceptance, but target verification makes B3 `22.472 tok/s / 0.6423x` true
   AR. Long pure INT8 also remains behind
   `HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED_LONG=1` because Qwen3.6 shares the
   geometry but fails quality.

The bounded route is retained and qualified for explicit single-request AR
capacity use; BF16 remains supported/default and owns the public MTP row.
Compact evidence:
[`initial Qwen3.8 INT8 frontier`](../../benchmarks/results/2026-08-15-qwen38-27b-int8-kv-quality-frontier-runtime-blocked.json),
[`bounded INT8 serving qualification`](../../benchmarks/results/2026-08-15-qwen38-27b-bounded-int8-kv-serving-qualification.json),
[`dedicated-XTX c1/c2/c4/c8 soak`](../../benchmarks/results/2026-08-15-qwen38-27b-dedicated-xtx-context-soak.json), and
[`actual context, W7900 quality, and concurrency frontier`](../../benchmarks/results/2026-08-16-qwen38-27b-actual-context-quality-w7900.json).

## Qwen3.6-27B scope refresh

The August 13 dense-27B work now separates quality, retained capacity, transient
prefill memory, and executable decode:

1. **The native consumer exists.** A separate
   `(Q heads, KV heads, head dim) = (24, 4, 256)` split-K instantiation keeps the
   original 16Q/2KV path intact. The reversed-page CPU-reference gate passes,
   and cached `rocprofv3` records the 24Q/4KV INT8 kernel at `73,321 ns` with a
   256-thread workgroup and zero scratch.
2. **Pure FP32-scale INT8 is not quality-admitted.** The complete 512/8 suite
   passes 10/11 prompts but `mixed_ja_en_translate` reaches only `77.78%`
   top-1, below the `90%` per-prompt gate. Its 4K/16 suite passes all 11 prompts
   at mean/max KL `0.002503/0.28625` and minimum-prompt top-1 `94.12%`; that
   later pass does not erase the required short-suite failure.
3. **Layer sensitivity is non-monotonic.** Prefix-4, prefix-8, prefix-12, and a
   five-layer sensitivity set all fail the 512 screen. A deterministic reverse
   greedy diagnostic selected BF16 full-attention indices
   `0,1,3,4,5,6,8,12,13`, leaving `2,7,9,10,11,14,15` INT8. That 9/7 map passes
   complete 512/8 and 4K/16 suites, including four heldouts, and bounded
   `mixed_v1` 8K/16K/32K rows with 100% top-1. Because the failing train prompt
   selected the map, this is a reproducible diagnostic frontier, not an
   independent promotion proof.
4. **The mixed map fails runtime/capacity admission.** At a 32,786-token
   allocation, live tracked ownership falls `18.177 -> 17.743 GiB`, but seven
   chunk-outer BF16 prefill-oracle pairs raise tracked peak to `18.625 GiB`,
   `0.448 GiB` above BF16. They project to `7 GiB` at 256K. Uniform mixed-INT8
   graph admission produced a GPU page fault in a disposable experiment and was
   reverted, so the executable route remains eager-only. On RX 7900 XTX at
   4K/128 it measures `28.124 tok/s`, `10.52%` below same-capacity BF16 graph
   decode at `31.430 tok/s`. A full-suite 32K attempt also hung the GPU; only the
   bounded single-prompt 32K quality row is retained.

The temporary BF16 prefill oracle is implementation-wide rather than a unique
27B algorithm. PARO reuses one layer-local pair, while GGUF chunk-outer prefill
keeps one pair per INT8-retained layer until prefill exits. The doubled 27B KV
head count makes each 256K pair `1 GiB`. This lifetime—not retained INT8 payload
or short/medium quality—is the present capacity blocker.

The earlier recent-token tail screen remains useful negative evidence: pure
host-emulated INT8 had lower mean KL than recent 4K/8K BF16 tails. A true
recent-token tail would additionally require two arenas per layer,
position-aware softmax merge, demotion, and transaction/copy/rollback support.
Do not implement it. If compact dense-27B KV is revisited, first remove or bound
the GGUF per-layer prefill-oracle lifetime and repair graph-safe mixed decode;
then rerun the complete multi-prompt quality and 256K capacity gates.

Compact evidence:
[`initial temporal-tail screen`](../../benchmarks/results/2026-08-13-qwen36-27b-int8-kv-temporal-tail-screen-blocked.json)
and [`native FP32-scale/mixed-layer outcome`](../../benchmarks/results/2026-08-13-qwen36-27b-int8-kv-fp32-mixed-layer-diagnostic.json).

## Scope and terminology

Three comparisons appear in this report and must not be conflated:

1. **Within-engine cache fidelity:** same engine and same model weights, changing
   only K/V storage. The final PARO INT8-vs-BF16 and llama.cpp Q8_0-vs-F16 rows
   are examples.
2. **Cross-engine same-weight parity:** exact same Q4_K_M file, but llama.cpp
   F16 K/V versus hipEngine GGUF BF16 K/V. This reveals baseline implementation
   drift; it does not isolate cache dtype.
3. **Cross-format context:** PARO W4 weights versus GGUF Q4_K_M weights and
   different K/V quantizers. This can calibrate scale, not prove one kernel is
   the cause of another row.

Other terms:

- **Retained K/V:** K/V still live after prefill and used by decode.
- **No shadow:** no persistent BF16 K/V cache exists beside INT8 retained K/V.
- **Transient prefill oracle:** chunk/layer-local BF16 K/V used to compute exact
  prefill attention before writing retained INT8. It is released before decode
  and is not a retained shadow, although it contributes to peak allocation.
- **Matched context / teacher forcing:** the candidate consumes the reference
  seed and generated tokens, so each scored logit row has the same token
  history.
- **Prompt-final row:** logits immediately after prefill. A `decode_steps=N`
  matched run contains this row plus N teacher-forced decode rows.
- **Independent rollout:** each route consumes its own greedy outputs. After the
  first mismatch, KL includes trajectory divergence and is not intrinsic cache
  error.

## Architectural contract and memory math

### `KVLiveSpans` remains the liveness ABI

Every paged K/V write and attention kernel consumes `KVLiveSpans` rather than a
scalar `(block_table, context_len)` shortcut. Dense BF16 and dense INT8 fill
uniform spans; compact DMS will fill per-head variable spans. Generation 2
extends that mandatory liveness object with a registered `KVStorageView` for
stable payload/scale/zero/codebook/tier planes. The scheduler consumes neither
raw pointers nor quantizer-specific metadata; it receives atomic resource claims
from the resolved `KVCacheBackend`. See
[`CONCURRENCY2.md`](CONCURRENCY2.md#swappable-kv-cache-backend-contract).

KV configuration has three independently modelled concerns:

| Concern | Examples | Scheduler-visible result |
| --- | --- | --- |
| Retention topology | dense paged, sliding/sink, DMS per-head compact | live spans and resource deltas |
| Hot codec/layout pipeline | BF16, FP8, per-token/head INT8, HIGGS/TurboQuant, AQUA residuals, mixed BF16/INT2 | backend pool plan, storage view, and kernel bundle |
| Tier/cold codec | device-only, host/NVMe offload, KVTC | maintenance work and tier resource claims |

These concerns may compose only when a registry factory validates the complete
combination and its quality artifact. “Storage dtype and eviction are
orthogonal” therefore does **not** mean every format is one enum toggle; AQUA
has cross-layer state, OSCAR-like layouts have protected BF16 and packed history
planes, and DMS changes physical liveness dynamically. It means none of them may
fork continuous batching, request completion, cancellation, or admission logic.

C2-8 now implements optional cold tiering with exactly that boundary:
`TieredKVCacheBackend` delegates every attention view to the hot backend and adds
fingerprinted/checksummed KVTC-style host/NVMe objects, cache/workspace claims,
tenant quotas, pin-aware LRU, and atomic offload/restore/rollback/drain work. A
synthetic host gate measures restore versus a recompute proxy but makes no model
TTFT claim; tiering remains default-off. See
[`2026-08-17-concurrency2-c2-8-tier-host-accepted.json`](../../benchmarks/results/2026-08-17-concurrency2-c2-8-tier-host-accepted.json).

### Qwen3.6/PARO dense K/V size

Only ten full-attention layers own dense K/V. The other 30 layers use recurrent
Conv/GDN state and are not part of the dense K/V byte calculation.

```text
BF16 bytes/token =
  10 layers * 2 KV heads * 256 head_dim * 2(K,V) * 2 bytes
= 20,480 bytes/token

INT8 payload bytes/token =
  10 * 2 * 256 * 2 * 1 byte
= 10,240 bytes/token

FP16 scale bytes/token =
  10 * 2 heads * 2(K,V) * 2 bytes
= 80 bytes/token

INT8 total before allocator padding ≈ 10,320 bytes/token
```

Approximate/current retained sizes:

| Context | BF16 retained K/V | INT8 retained K/V | Interpretation |
| ---: | ---: | ---: | --- |
| 128K | `2.690 GB` | `1.355 GB` | INT8 saves about 49.6%. |
| 256K | about `5.37 GB` projected | `2.708 GB` measured | 256K INT8 is approximately the retained footprint of 128K BF16. |

The final compact persistent prefill table uses `4,096 x 1,025` INT32 entries
(`16,793,600` bytes) at 256K instead of a prompt-rows-by-blocks table. The 128K
table is `8,404,992` bytes. This metadata change reclaimed `0.986 GiB` and
produced the final `1.029 GiB` margin; it does not alter retained K/V fidelity.

### Non-negotiable rules

- **No persistent BF16 shadow for an INT8 claim.** Chunk-local transient BF16 is
  allowed only when its lifetime and byte count are audited.
- **Retention, hot codec/layout, and cold tiering stay composable.**
  `paged_int8`, `dms_int8`, mixed-tier, AQUA/HIGGS-like, and future formats
  register complete `KVCacheBackend` pool/storage/kernel bundles, not engine or
  scheduler branches.
- **Every backend claims every plane atomically.** Payload, scales/zeros,
  codebooks/predictors, protected BF16 regions, transaction state, demotion or
  reconstruction workspace, mirrors, and cold transfers are admission
  resources; no codec may discover them after scheduling.
- **Replacing a KV backend never replaces continuous batching.** The common
  c1-c32 lifecycle/conservation suite is required for each promoted
  topology+codec composition.
- **Capacity rows record tracked peak, sampled HIP memory, retained payload and
  scales, transient metadata, and no-shadow evidence.**
- **Quality gates precede support or speed claims.** A route that fits but fails
  fidelity remains a capacity diagnostic.
- **Fused INT8 attention retains an unfused/reference path** for correctness and
  bisection.

## Accuracy methodology

### Primary gate

[Execution profiles](../EXECUTION-PROFILES.md) §§3–5 govern promotion.
The KL and token thresholds in historical runs explain those decisions only.
Keep KL, agreement, first mismatch, reference-token rank and per-position rows
as diagnostics. All logits must be finite.

For the long-context drift comparison:

1. Run BF16 reference prefill and retain the prompt-final full-logit row.
2. Greedily choose the BF16 reference token.
3. For each decode step, feed the BF16 token into both BF16 and candidate
   sessions.
4. Capture full logits after each identical input.
5. Compute KL as `KL(reference || candidate)`, top-1 agreement, first mismatch,
   and candidate rank of the reference top-1.
6. Audit K/V memory before accepting any result.

This protocol removes rollout cascade. Independent-rollout rows are retained
only to show behavioral divergence and first mismatch.

### Controls and transfer discipline

- A same-format repeatability control must be zero or numerically explained.
- Short-context passes are screens, not promotion evidence. Candidates transfer
  through 4K before an expensive 128K gate.
- Format emulation ranks ideas but does not substitute for a native runtime gate.
- Repeated token `9707` is a deterministic numerical probe, not a natural
  quality benchmark.
- Functional checks are scored only when the BF16 reference first answers the
  independently known task correctly. We do not relabel BF16 output as truth.

## Complete accuracy evidence

### 1. Historical Qwen3.5 bring-up: valid kernel evidence, superseded product evidence

The May 18 Qwen3.5/PARO E2E fixture reported `max_kl=0.015328`, 100% top-1,
and matching generated IDs. It validated the initial writer, scale handling,
INT8 split-K/GQA decode, and no-shadow layout. The old KVCACHE status promoted
that result too broadly to “256K passes correctness.”

It did **not** test the current Qwen3.6 packed model on a 128K matched history.
The current support decision therefore treats these rows as historical
bring-up/capacity evidence only:

- [`2026-05-18-hipengine-qwen35-int8-kv-128k-quality-perf-diagnostic.json`](../../benchmarks/results/2026-05-18-hipengine-qwen35-int8-kv-128k-quality-perf-diagnostic.json)
- [`2026-05-18-hipengine-qwen35-int8-kv-aotriton-query-reuse-diagnostic.json`](../../benchmarks/results/2026-05-18-hipengine-qwen35-int8-kv-aotriton-query-reuse-diagnostic.json)

### 2. Qwen3.6 independent-rollout rejection

The first current-model gate used independently greedy 128K/128 trajectories:

| Scales | Mean / max KL | Top-1 | First generated mismatch | Verdict |
| --- | ---: | ---: | ---: | --- |
| FP16 per-token/head | `3.76460 / 10.07964` | `3.88%` | index 2 | Reject |
| FP32 per-token/head | `3.63001 / 10.01983` | `7.75%` | index 2 | Reject |

FP32 scales did not solve the problem, which rules out scale storage precision
as the dominant explanation. Because histories diverge at index 2, later KL is
behavioral divergence rather than intrinsic error. These rows rejected support
but motivated the matched-context harness:

[`2026-07-12-w7900-v030-paro-context-capacity.json`](../../benchmarks/results/2026-07-12-w7900-v030-paro-context-capacity.json).

### 3. Qwen3.6 matched-context sweep

The clean BF16-reference-token sweep shows failure at every tested length:

| Workload | Mean / max KL | Top-1 | First top-1 mismatch | Verdict |
| --- | ---: | ---: | ---: | --- |
| 512/16 | `0.53849 / 1.64209` | `52.94%` | position 2 | Reject |
| 4K/16 | `0.56875 / 1.73523` | `52.94%` | position 2 | Reject |
| 32K/16 | `1.56717 / 3.16370` | `11.76%` | position 1 | Reject |
| 128K/16 final clean | **`0.85128 / 4.97382`** | **`41.18%`** | position 3 | **Reject** |

The final 128K row reproduces on clean commit `d6504544`; all 17 positions are
finite and the no-shadow audit passes. The result is not a cascade artifact.
The non-monotonic KL/top-1 values also show why one context cannot be used to
extrapolate another.

Artifacts:

- [`2026-07-13-w7900-paro-int8-kv-fidelity-baseline.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-fidelity-baseline.json)
- [`2026-07-13-w7900-paro-int8-kv-accuracy-outcome.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-accuracy-outcome.json)

### 4. Format reconstruction screen

A clean 512/8 real-cache capture emulated candidate K/V reconstructions before
teacher-forced decode. The target was 256K storage with at most 1 GiB extra over
all-layer per-token/head INT8. These values rank ideas inside that emulation;
they are not native production gates.

| Candidate | K / V representation | Mean KL | Top-1 | Extra bytes at 256K | Result |
| --- | --- | ---: | ---: | ---: | --- |
| baseline max-abs | per-head INT8 / INT8 | `0.34450` | `66.67%` | 0 | Reject |
| calibrated clip | 0.999 clip INT8 / INT8 | `0.24194` | `66.67%` | 0 | Reject |
| clip 0.99 | clipped INT8 / INT8 | `0.65708` | `44.44%` | 0 | Reject |
| group64 | group64 INT8 / INT8 | `0.16157` | `100%` | `0.059 GiB` | Reject KL |
| group32 | group32 INT8 / INT8 | **`0.14177`** | `77.78%` | `0.137 GiB` | Best mean KL within budget; reject top-1/KL |
| group16 | group16 INT8 / INT8 | `0.89119` | `55.56%` | `0.293 GiB` | Reject |
| K group16 | group16 K / per-head V | `0.20089` | `77.78%` | `0.146 GiB` | Reject |
| V group16 | per-head K / group16 V | `0.23199` | `55.56%` | `0.146 GiB` | Reject |
| INT8 K + BF16 V | INT8 / BF16 | `0.23403` | `77.78%` | `1.240 GiB` | Reject and over budget |
| BF16 K + INT8 V | BF16 / INT8 | `0.14873` | `100%` | `1.240 GiB` | Reject KL and over budget |

Additional observations:

- K and V absolute distributions differ, but calibrated 0.999 clipping improves
  normalized reconstruction RMSE only marginally and does not approach the
  logit gate.
- Keeping K in BF16 helps more than keeping V in BF16 in this screen, but costs
  about 1.24 GiB at 256K and still fails KL.
- Finer groups are not monotonically better: group16 is worse than group32/64.
- No screened all-layer format passes both thresholds even at 512/8.

Artifact:
[`2026-07-13-w7900-paro-kv-format-ablation.json`](../../benchmarks/results/2026-07-13-w7900-paro-kv-format-ablation.json).

### 5. Mixed retention and residual policy transfer

Follow-up emulation tested selective BF16 layers/heads, group32/group64,
K/V-mixed retention, and sink/recent BF16 residual windows.

| Candidate | Screen result | Transfer result | Memory consequence |
| --- | --- | --- | --- |
| group64 + BF16 layers 0-2 + sink/recent 64 | 512/8 passes: KL `0.00445`, top-1 `100%` | 4K/8 KL `0.02467`, top-1 `66.67%`: reject | `+0.787 GiB` over baseline |
| baseline INT8 + BF16 layers 0-2 + sink/recent 64 | 512/8 passes: KL `0.02281`, top-1 `100%` | 4K/8 KL `0.02173`, top-1 `77.78%`: reject | `+0.746 GiB` |
| group64 + BF16 layers 0-3 | 4K/8 KL `0.00998`, top-1 `88.89%` | 4K/16 KL `0.03254`, top-1 `76.47%`: reject | `+1.027 GiB`; nearly consumes compact-table gain |
| group32 + BF16 sensitive layers 0,2,4 | — | 4K/16 KL `0.04136`, top-1 `82.35%`: reject | `+0.840 GiB` |
| per-head/baseline prefix-four follow-up | — | 4K/16 KL `0.04922`, top-1 `64.71%`: reject | about `+0.992 GiB` |
| sink/recent 512 variants | No recovery | 4K top-1 remains below gate | Additional retained BF16 rows |

Single-layer sensitivity at 4K identified layers 2, 0, and 4 as the least-bad
individual interventions, but combinations were non-additive and still failed.
The decisive result is transfer failure: **a 512 pass is not retainable evidence
for 4K or 128K**. No rejected format/policy was implemented in production.

Artifact:
[`2026-07-13-w7900-paro-kv-policy-ablation.json`](../../benchmarks/results/2026-07-13-w7900-paro-kv-policy-ablation.json).

### 6. Bounded functional checks

The first free-generation suite covered retrieval, multihop, aggregation,
long-document revision handling, and code. BF16 itself scored 0/5 strict
`FINAL:` answers, so both BF16 and INT8 were `reference_unscorable`. Every
BF16/INT8 generated token-ID row differed, which proves behavioral change but
not which output is correct. The suite therefore cannot support a “no
regression” or “breakage” conclusion.

The replacement uses independently known A-D answers. Both policies consume an
identical fixed assistant prefix, `The correct option is `, and the next token
is scored only among the declared A-D label tokens. An INT8 row counts only
when BF16 first chooses the known-correct option.

| Context | BF16-qualified | INT8 retained | Qualified regressions | Interpretation |
| ---: | ---: | ---: | --- | --- |
| 4K | 2/5 | 1/2 | multihop `D -> C` | Expected-choice margin moves `+0.3036 -> -0.2385`; full-logit KL is `0.42265`. INT8 changes a bounded functional decision. |
| 32K | 3/5 | 3/3 | none | Multihop, aggregation, and long-document remain correct at KL `0.45807`, `0.03534`, and `0.21307`; long-document margin narrows `0.6973 -> 0.1024`. |

This gives a precise answer: large KL **can** flip a task decision, but it does
not imply every answer changes. The evidence remains partial because BF16
qualifies only 2/5 at 4K and 3/5 at 32K, and restricted-choice scoring is not
free generation or a broad benchmark.

Artifact and committed suite:

- [`2026-07-13-w7900-paro-int8-kv-functional-mc.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-functional-mc.json)
- [`benchmarks/prompts/kv-int8-long-context-mc.jsonl`](../benchmarks/prompts/kv-int8-long-context-mc.jsonl)

### 7. GGUF Q4_K_M INT8 K/V history

GGUF has a separate accuracy history from PARO because its Q4_K_M weights,
activation distributions, and resident execution path differ. These June rows
are still useful localization evidence, but they predate the final July 13
protocol-matched llama.cpp harness and should not be mixed across protocols.

#### Pure no-mirror runtime and host-QDQ formats

The actual pure GGUF per-token/head FP32-scale runtime stored all ten
full-attention layers as INT8 with no BF16 mirrors. Its fixed repeated-token
seed-plus-one-decode rows all failed:

| Workload | Mean / max KL | Top-1 | Verdict |
| --- | ---: | ---: | --- |
| 128/1 | `0.08240 / 0.16480` | `50%` | Reject |
| 512/1 | `0.05698 / 0.11396` | `100%` | Reject KL |
| 4K/1 | `0.15398 / 0.30795` | `50%` | Reject |

FP16 scales at 512/1 also reject (`0.12144`, 100% top-1). A native block16
runtime remains primitive-correct but rejects model quality; pure 4K/1 records
mean KL `0.24063`, top-1 `50%`, and prefix-eight block16 still has top-1 `50%`
despite mean KL `0.0001505`.

Host QDQ screens replayed reconstructed rows through BF16 storage and therefore
rank formats rather than prove native kernels:

- Q8_0-like block32 at pure 4K/1 rejects with FP16-scale KL `0.57147` and
  FP32-scale KL `0.12349`, both 0% top-1.
- block16/block64 and mixed K/V layouts also reject the pure 4K screen.
- block1 FP16/FP32 passes numerically, but per-scalar scale metadata is about
  150%/250% of BF16 K/V, so it is not a compression format.

#### Hybrid layer retention and sensitivity

Layer probes found severe downstream amplification from early full-attention
quantization. In the June decomposition, value quantization dominated local
layer-0 error. A 3-BF16/7-INT8 suffix passed one 4K/1 gate at mean/max KL
`0.01403/0.02805`, 100% top-1, but failed 128K/128 at mean/max KL
`3.84901/12.29836`, `16.28%` top-1, with a prompt-final mismatch.

A prefix sweep over 32K/64K/128K found that prefixes 3-8 failed before a
layer-local prefill-oracle correction; prefix 9 was the first passing 128K/128
layout (`0.000259`, `96.90%` top-1) but tracked `25.112 GiB`. With the corrected
layer-local oracle, prefix 8 (8 BF16 + 2 INT8 layers) passes 128K/16 at
`0.005294`, `94.12%` top-1 and 128K/128 at `0.014484`, `96.12%` top-1. It still
peaks at `25.239 GiB`, above both the 24 GiB target and the BF16 reference, so it
is a safety/correctness hybrid rather than a useful capacity solution.

Other localization attempts did not improve the product boundary:

- Key-only INT8/BF16-value kernels pass primitive CPU-reference checks, but pure
  4K/1 rejects at KL `0.87312`, 0% top-1. Prefix 7 passes 128K/16 at KL
  `0.00741`, `94.12%` top-1 but peaks `25.554 GiB`; no promotion.
- Non-contiguous three-INT8-layer masks that avoid sensitive layers still fail
  the 128K/16 gates.
- The block16 hybrid is no better than the per-token/head prefix-eight guard and
  has higher short-gate peak memory.

#### Generated-corpus diagnostic versus old llama.cpp Q8_0

A separate June 24 generated-corpus comparison used different metric scopes:
hipEngine scored prompt-final plus decode rows, while `llama-perplexity` scored
corpus positions. On that corpus, pure hipEngine FP32 per-token/head INT8 was
mixed at 128/1 and 512/1, but passed 4K/1 (`0.001260`, 100% top-1) and 4K/16
(`0.007812`, `94.12%` top-1). The then-used llama.cpp build reported:

| Context | llama.cpp Q8_0 corpus mean / max KL | Same-top | Guard mapping |
| ---: | ---: | ---: | --- |
| 128 | `0.09076 / 0.09076` | `98.41%` | Reject KL |
| 512 | `0.90970 / 13.89132` | `83.92%` | Reject |
| 4K | `1.42488 / 23.20883` | `84.56%` | Reject |

Those rows use a different llama.cpp build, corpus-position metric, and context
protocol, so their absolute KL is not directly comparable. They are now
qualitatively consistent with the exact mixed-prompt C-API rejection below; the
repeated-token 128K pass is retained only as a saturation control.

Current GGUF conclusion: pure/coarse INT8 remains diagnostic, while the
quality-passing prefix-eight hybrid saves too little and exceeds the target
memory envelope. BF16 remains the supported GGUF K/V path until these rows are
refreshed under the current runtime and exact multi-prompt protocol.

GGUF accuracy artifacts:

- [`2026-06-22-gguf-q4km-int8kv-hybrid-correctness.json`](../../benchmarks/results/2026-06-22-gguf-q4km-int8kv-hybrid-correctness.json)
- [`2026-06-23-w7900-gguf-q4km-int8kv-hybrid-128k-quality-rejected.json`](../../benchmarks/results/2026-06-23-w7900-gguf-q4km-int8kv-hybrid-128k-quality-rejected.json)
- [`2026-06-23-w7900-gguf-q4km-int8kv-prefix-sweep.json`](../../benchmarks/results/2026-06-23-w7900-gguf-q4km-int8kv-prefix-sweep.json)
- [`2026-06-24-w7900-gguf-q4km-int8kv-prefill-oracle-prefix8.json`](../../benchmarks/results/2026-06-24-w7900-gguf-q4km-int8kv-prefill-oracle-prefix8.json)
- [`2026-06-24-w7900-gguf-q4km-int8kv-block16-diagnostic.json`](../../benchmarks/results/2026-06-24-w7900-gguf-q4km-int8kv-block16-diagnostic.json)
- [`2026-06-24-w7900-gguf-q4km-int8kv-keyonly-diagnostic.json`](../../benchmarks/results/2026-06-24-w7900-gguf-q4km-int8kv-keyonly-diagnostic.json)
- [`2026-06-24-w7900-gguf-q4km-int8kv-noncontiguous-mask-diagnostic.json`](../../benchmarks/results/2026-06-24-w7900-gguf-q4km-int8kv-noncontiguous-mask-diagnostic.json)
- [`2026-06-24-w7900-gguf-q4km-pure-int8kv-layout-sweep.json`](../../benchmarks/results/2026-06-24-w7900-gguf-q4km-pure-int8kv-layout-sweep.json)
- [`2026-06-24-w7900-gguf-q4km-matched-int8kv-quality-sweep.json`](../../benchmarks/results/2026-06-24-w7900-gguf-q4km-matched-int8kv-quality-sweep.json)

## Comparative calibration

### Repeated-token historical calibration

| Repeated 128K/16 comparison | Weight identity within row | Mean / max KL | Top-1 | Current interpretation |
| --- | --- | ---: | ---: | --- |
| llama.cpp F16 K/V vs F16 K/V repeatability | Identical Q4_K_M | `0 / 0` | `100%` | Deterministic control |
| llama.cpp Q8_0 K/V vs F16 K/V | Identical Q4_K_M | `0.00521 / 0.08749` | `100%` | Saturation control; not representative fidelity evidence |
| hipEngine GGUF BF16 K/V vs llama.cpp F16 K/V | Same exact Q4_K_M file | `0.26606 / 4.51481` | `100%` | Cross-engine prompt-final rejection |
| hipEngine PARO INT8 K/V vs BF16 K/V | Identical W4-PARO | `0.85128 / 4.97382` | `41.18%` | Reject |

The old llama.cpp row remains mechanically valid: its 16 decode-only positions
average KL `0.00006487`, and F16/F16 is exactly zero. It no longer establishes
that Q8_0 is accurate on representative context because every prompt and every
teacher token is the same ID `9707`.

### Exact mixed-prompt llama.cpp Q8_0 isolation

The public-C-API harness now accepts exact token IDs and independent candidate K
and V cache types. On identical Q4_K_M weights and exact `mixed_v1` 4K/16
teacher history, F16/F16 remains exactly zero, but all native Q8 rows fail mean
KL:

| llama.cpp candidate K / V | Mean / max KL | Top-1 | Verdict |
| --- | ---: | ---: | --- |
| F16 / F16 control | `0 / 0` | `100%` | Deterministic control |
| **Q8_0 / Q8_0** | **`0.075654 / 1.26009`** | **`94.12%`** | Reject KL (1.51x limit) |
| Q8_0 / F16 | `0.096682 / 1.56852` | `94.12%` | Reject KL |
| F16 / Q8_0 | `0.243219 / 3.99543` | `94.12%` | Reject KL; largest isolated sensitivity |

The repeated 4K/16 full-Q8 control is `0.00000619/0.00003186`, 100% top-1:
mixed input raises mean KL 12,227x. All mixed Q8 rows flip the same `decode_3`
boundary. A second full-Q8 run reproduces every per-position KL, top-1, and
reference rank exactly.

Source audit explains the arithmetic but not a hidden F16 cache. Q8_0 stores 32
signed INT8 values plus one FP16 scale, written directly from FP32 K/V. Q8 K
attention quantizes the scaled FP32 query to Q8_1 block32 and uses INT8 `dp4a`
with FP32 scaled accumulation. On RDNA3, Q8 V dequantizes to FP16 and the
softmax-weight/V accumulation uses FP16 before FP32 output. V-only Q8 is worse
than K-only, while full Q8 is better than either, so K/V errors interact and
partially cancel rather than add.

Artifacts:
[`2026-07-13-w7900-llamacpp-q8-kv-matched-quality.json`](../../benchmarks/results/2026-07-13-w7900-llamacpp-q8-kv-matched-quality.json)
and
[`2026-07-13-w7900-gguf-q8-kv-protocol-arithmetic-isolation.json`](../../benchmarks/results/2026-07-13-w7900-gguf-q8-kv-protocol-arithmetic-isolation.json).

### Same-weight hipEngine GGUF bridge

To separate weight-format mismatch from engine drift, llama.cpp exported its
F16 reference logits and hipEngine ran BF16 K/V on the exact same Q4_K_M file,
prompt, and teacher history.

- All 17 positions: mean/max KL `0.26605665/4.51480768`, 100% top-1: formal
  aggregate rejection.
- Prompt-final row alone: KL `4.51480768`, top-1 still matches.
- Sixteen teacher-forced decode rows: mean/max KL
  `0.00050971/0.00108810`, 100% top-1.

The bridge localizes a major cross-engine discrepancy to bulk-prefill output,
not steady teacher-forced decode. Until prompt-final parity is understood,
cross-engine raw KL should not be used as an oracle for within-PARO K/V error.
Within-engine reference normalization remains authoritative.

Artifact:
[`2026-07-13-w7900-gguf-llamacpp-matched-parity.json`](../../benchmarks/results/2026-07-13-w7900-gguf-llamacpp-matched-parity.json).

## Current capacity evidence

### Final W7900 Qwen3.6 rows

| Route | Workload | Tracked peak | Sampled HIP peak | 24 GiB margin | Retained K/V | Quality status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| PARO BF16 K/V | 128K/128 | `22.124 GiB` | `21.107 GiB` | `1.876 GiB` | `2.690 GB` | Supported reference path |
| PARO INT8 per-token/head K/V | 256K/128 | **`22.971 GiB`** | **`21.041 GiB`** | **`1.029 GiB`** | **`2.708 GB`** | Layout/capacity pass; quality rejected |

The compact metadata change improves the July 12 INT8 row:

```text
tracked peak: 25,723,838,504 -> 24,665,296,404 bytes
              23.957 -> 22.971 GiB
change:       -1,058,542,100 bytes (-0.986 GiB, -4.115%)
24 GiB margin: 0.043 -> 1.029 GiB
```

One-shot diagnostic timing is effectively flat/noise-level relative to the
prior row: prefill `632.837 -> 631.457 tok/s`, decode
`40.066 -> 40.008 tok/s`. This is a memory/capacity result, not a speed claim.
The retained INT8 payload is `2,686,976,000` bytes and FP16 scales are
`20,992,000` bytes. No persistent BF16 K/V shadow is present.

The transient BF16 prefill oracle still exists and contributes to high-water;
it is reused/released before decode. Removing it is future memory work, not a
way to repair decode fidelity.

Artifact:
[`2026-07-13-w7900-paro-int8-kv-accuracy-outcome.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-accuracy-outcome.json).

## What the evidence says—and does not say

### Supported conclusions

1. **The capacity engineering works.** Dense 256K INT8 fits below the tracked
   24 GiB target with no persistent BF16 shadow.
2. **The current Qwen3.6 PARO representation is not fidelity-safe.** Failure
   persists under identical token histories and is not rollout cascade.
3. **Scale dtype is not the primary issue.** FP32 scales remain far outside the
   gate.
4. **Simple clipping is insufficient.** Reconstruction RMSE changes little and
   logit quality remains poor.
5. **More granular quantization is not monotonic.** group64/group32 improve some
   metrics; group16 regresses.
6. **K/V sensitivity depends on representation and arithmetic.** Earlier host
   screens made K look more sensitive; native llama.cpp mixed isolation makes
   V-only Q8 substantially worse, and full K+V Q8 shows partial error
   cancellation. One-sided RMSE is not a universal format rule.
7. **Layer/residual fixes do not transfer reliably.** Short-context passes fail
   at 4K, and 4K/8 near-passes degrade over 16 steps.
8. **High KL is a risk signal, not a task-failure count.** One qualified 4K
   answer flips; three qualified 32K answers survive despite substantial KL.
9. **Repeated-token eight-bit passes do not establish representative quality.**
   llama.cpp Q8_0, hipEngine native per-head INT8, and every host reconstruction
   are near-exact on repeated token 9707 but fail the exact mixed 4K transfer.
10. **Cross-engine prompt-final math is not yet aligned.** Decode-only parity is
    much closer than aggregate parity on the same GGUF.
11. **GGUF and PARO sensitivity differ.** GGUF can pass with only two late
    full-attention layers quantized, but that hybrid exceeds 24 GiB and saves no
    useful capacity; pure and coarser GGUF layouts remain unpromoted.

### Unsupported conclusions

- “256K INT8 is supported because it allocates.” It is not.
- “The old Qwen3.5 fixture proves current Qwen3.6 quality.” It does not.
- “Every large-KL row breaks user-visible output.” The bounded 32K tasks disprove
  that simplification.
- “llama.cpp is a direct oracle for PARO.” Weight and implementation contracts
  differ.
- “PARO accuracy transfers to GGUF, or vice versa.” The retained evidence shows
  materially different layer/format sensitivity.
- “group32/group64 should be implemented because a 512 or repeated-token probe
  improved.” Neither transferred through the mixed gate; native llama.cpp Q8_0
  also rejects there.
- “Direct integer-dot attention necessarily repairs host-reconstruction KL.” It
  helps native llama.cpp group32 relative to host group32, but native hipEngine
  per-head is 48.98% worse than its reconstruction row on the same mixed prompt.
- “The five-task functional probe proves broad quality.” It is partial,
  restricted-choice evidence only.

## INT8 accuracy optimization workflow

When comparing representation error, measure **matched-context logit fidelity**. Every
candidate consumes the same model weights, prompt, positions, and teacher-forced
token history as the unquantized BF16 K/V reference. Under that contract, lower
KL is direct evidence that the candidate output distribution is closer to the
unquantized cache; higher top-1/top-k agreement is supporting evidence that fewer
decision boundaries move. Downstream task benchmarks remain necessary for
promotion, but running them for every representation hypothesis would reduce
iteration velocity without improving the local optimization signal.

### Metric policy

| Metric | Development use | Direction / interpretation |
| --- | --- | --- |
| Mean `KL(BF16 || candidate)` | Primary representation-ranking metric | Lower is better; compare only identical matched contexts. |
| Maximum per-position KL | Tail-risk guard | Lower is better; prevents a good mean from hiding one catastrophic step. |
| Top-1 agreement | Greedy-decision fidelity | Higher means fewer flips. Inspect the margins. |
| Top-k overlap (`k=5`, `k=10`) | Near-boundary stability | Higher is better; distinguishes a small rank swap from loss of the reference candidate set. |
| BF16 top-1 rank under candidate logits | Decision-boundary diagnostic | Lower is better; rank `1` is exact top-1 retention. |
| K/V reconstruction error | Mechanism/debugging metric only | Useful for localization, but never overrides worse model-logit fidelity. |
| Task accuracy / executable outcome | Milestone and promotion evidence | Required before support/default claims; not part of every inner-loop screen. |

Top-1 can change when logits are close. Use matched-context KL to investigate
representation error, not to accept or reject a cache format. Free-running
trajectories confound that comparison once token histories diverge. Use
[the production checks](../EXECUTION-PROFILES.md#4-the-production-quality-gate)
for operator accuracy, model quality and ownership.

### Escalation ladder and wall-time budget

| Stage | Workload | When it runs | Intended wall time | Decision |
| --- | --- | --- | ---: | --- |
| S0: host reconstruction | Captured K/V tensors; no new model session | Every math/layout edit | Seconds | Reject non-finite, shape-invalid, or clearly dominated formats. |
| S1: fast numerical screen | Fixed small prompt mix, `512/8`, BF16-matched teacher forcing | Every credible format hypothesis | **At most 10 minutes total** for the candidate set | Rank by mean KL, then top-1/top-k and memory fit. Diagnostic only. |
| S2: transfer | Promising candidates, `4K/16` | Before longer runs | Minutes, run separately | Investigate short-context overfit or decode-step accumulation. |
| S3: long-context screen | Native candidate, clean `128K/16` | Before claiming that scope | Full benchmark wall time allowed | Check finite logits, actual dispatch and cache ownership. Report KL and top-1. |
| S4: functional/task gate | Bounded natural suite, then broader long-context/reasoning/code/agentic tasks | At milestones and before support/default status | Separate scheduled run | Measure user-visible impact; report BF16 and candidate absolute scores plus paired deltas. |

The S1 prompt mix is fixed before candidate measurement and contains more than a
single repeated-token prompt when practical. It is a screening fixture, not a
benchmark to tune against. Any S1 winner must transfer through S2 and S3 on
held-out shapes; prompt-specific or 512-only improvements are rejected.

### Harness and benchmark notes

| Harness / evidence | Fast-loop role | Claim boundary |
| --- | --- | --- |
| `scripts/qwen35_paro_kv_format_ablation.py` | Primary S0/S1 emulation screen; load one BF16 resident-weight session, reset request state across formats, and emit KL/top-1/top-k plus 256K memory projections. | Ranks representations only; reconstructed BF16 cache and current-row semantics are not a native production result. |
| `scripts/qwen35_paro_int8_kv_quality_sweep.py` | S2/S3 native matched-context comparison. | Drift diagnostics for the named model/context/history; not downstream task accuracy. |
| `scripts/qwen35_paro_kv_functional_mc.py` | Small milestone smoke after a candidate survives numerical transfer. `--limit`/category selection may be used for developer sanity, while the full retained row remains canonical. | Restricted-choice evidence only; never a broad natural-task claim. |
| RULER/NoLiMa/HELMET-RAG-style length subsets | Later long-context retrieval/reasoning coverage. | Run for finalist/promoted formats, not each quantizer edit. |
| MATH/HumanEval/IFEval/BFCL-Memory-style subsets | Reasoning, executable code, instruction, and agentic/tool-call coverage. | Required to characterize real-world impact; score against ground truth rather than BF16 text equality. |

The external research pack was reviewed read-only at
`~/amd-gpu-tuning/reference/kvcache-quantization-research@a0bb333`
(the user-named `~/github/shisa-ai/kvcache-quantization-research` path was
not present on this host). It reinforces K/V-asymmetric treatment, chunked
KIVI-style keys, Hadamard rotation, cross-layer AQUA residual prediction, and a
cheap-before-expensive eval ladder. hipEngine screens those ideas in its own
NumPy/BF16 reconstruction harness before considering native HIP work; external
Torch/HF cache code is reference material, not a runtime dependency. The
KVarN-specific screen additionally follows the official read-only
`huawei-csl/KVarN@7586257f` reference: eight best-so-far log-domain Sinkhorn
passes, K-per-channel/V-per-token affine RTN, and a permanent 128-token BF16
sink. hipEngine evaluates that pipeline at INT8 for an apples-to-apples dense
INT8 representation test; it does not claim the shipped KVarN preset with
4-bit keys and 2-bit values.

The first externally informed S1 candidate set is deliberately bounded:

| Candidate | Screened representation | Why it is included |
| --- | --- | --- |
| Current baseline | Symmetric INT8 per token/head with one scale | Native-format anchor. |
| Hadamard group32 | Deterministic orthogonal channel rotation, group32 INT8, inverse reconstruction | Tests whether spreading channel outliers improves the already-promising group32 geometry. |
| KIVI-style INT8 | Chunked per-channel K plus per-token/group V with an unquantized incomplete residual block | Tests the established K/V asymmetry under online-feasible chunk semantics. |
| KVarN-informed INT8 | Full-head Hadamard rotation; eight-pass best-so-far log-domain variance normalization; K-per-channel/V-per-token affine INT8 tiles; 128-token BF16 sink and incomplete tail | Tests KVarN's error-accumulation mechanism at eight bits. This is a source-aligned representation emulation, not a native kernel or the official 4-bit-key/2-bit-value preset. |

### Current S1/S2 outcome

The clean W7900 screen at `d0b56364` completed in **28.78 seconds** including
model/session setup, well inside the 600-second budget. It used one fixed
512-token mixed English/Japanese/code/math/tool-token prompt (36 distinct token
IDs), scored the prompt-final row plus eight BF16-teacher-forced decode rows,
and projected storage at 256K:

| S1 candidate | Mean / max KL | Top-1 | Top-5 / top-10 overlap | Extra bytes vs baseline at 256K | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Per-token/head max-abs baseline | `0.36841 / 1.20200` | `66.67%` | `71.11% / 77.78%` | 0 | Reject; anchor |
| **Hadamard group32** | **`0.13342 / 0.45135`** | `77.78%` | `84.44% / 84.44%` | `0.137 GiB` | Lowest mean KL; advance only this row |
| KIVI-style INT8 | `0.16667 / 0.60739` | **`88.89%`** | **`86.67% / 88.89%`** | `0.178 GiB` | Best S1 decision fidelity, but higher primary KL |
| KVarN-informed INT8 | `0.27125 / 1.25017` | **`88.89%`** | `77.78% / 80.00%` | `0.073 GiB` | Better than baseline mean KL; no gate pass |

Hadamard group32 then transferred to the separate 4K/16 emulation in 29.17
seconds. Top-1 was `94.12%`, but mean/max KL was `0.15512/1.14267`, so the
old S2 screen stopped the experiment. No native HIP kernel, 128K gate, or
downstream task benchmark was run. Model quality remains unknown. Compact evidence:
[`2026-07-13-w7900-paro-int8-kv-external-format-screen.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-external-format-screen.json).

### Same-weight GGUF Hadamard/KIVI isolation

A clean `f0d9ac25` W7900 screen repeats the same fixed mixed-prompt ladder on
hipEngine GGUF with the exact Q4_K_M file used by the llama.cpp calibration. It
adds a raw group32 row to isolate llama.cpp Q8_0's 32-value scale geometry from
Hadamard rotation. Every row passes 512/8, with plain group32 lowest on mean KL:

| GGUF representation | 512/8 mean / max KL | Top-1 | Top-5 / top-10 |
| --- | ---: | ---: | ---: |
| Per-token/head max-abs | `0.0001646 / 0.0005551` | `100%` | `100% / 97.78%` |
| **Plain group32 / Q8_0 geometry** | **`0.0000812 / 0.0003984`** | `100%` | `95.56% / 97.78%` |
| Hadamard group32 | `0.0000974 / 0.0003191` | `100%` | `95.56% / 97.78%` |
| KIVI-style INT8 | `0.0001753 / 0.0012793` | `100%` | `97.78% / 97.78%` |

The complete four-row 4K/16 transfer then rejects every candidate:

| GGUF representation | 4K/16 mean / max KL | Top-1 | Top-5 / top-10 | Verdict |
| --- | ---: | ---: | ---: | --- |
| **Per-token/head max-abs** | **`0.12779 / 2.03039`** | `88.24%` | `90.59% / 91.18%` | Lowest KL; reject both gates |
| Plain group32 / Q8_0 geometry | `0.28106 / 4.39924` | `88.24%` | `91.76% / 91.18%` | Reject |
| Hadamard group32 | `0.25180 / 4.09533` | **`94.12%`** | `91.76% / 90.59%` | Top-1 pass; reject KL |
| KIVI-style INT8 | `0.33306 / 5.43878` | `88.24%` | **`94.12% / 92.94%`** | Reject |

The dominant failure is the BF16-matched `decode_3` row. Hadamard retains 16/17
top-1 decisions; the other formats also miss `decode_4`. Reversing candidate
order reproduces all per-position KL values and candidate top-1 IDs exactly,
ruling out reset/order contamination. This host emulation reconstructs BF16 and
does not reproduce llama.cpp's direct Q8_0 attention, so this first result
isolates block32 geometry only. Compact evidence:
[`2026-07-13-w7900-gguf-int8-kv-external-format-screen.json`](../../benchmarks/results/2026-07-13-w7900-gguf-int8-kv-external-format-screen.json).

### Prompt and native-arithmetic isolation

The follow-up holds model weights, context shape, teacher forcing, and token IDs
fixed while changing prompt profile and arithmetic. Repeated token 9707 makes
all three hipEngine host representations pass 4K/16:

| Host representation | Repeated mean / max KL | Top-1 | Mixed mean KL |
| --- | ---: | ---: | ---: |
| Per-token/head | `0.00000233 / 0.00000933` | `100%` | `0.12779` |
| Group32 | **`0.00000169 / 0.00000531`** | `100%` | `0.28106` |
| Hadamard group32 | `0.00000193 / 0.00000801` | `100%` | `0.25180` |

The existing native per-head path supplies a same-engine arithmetic control.
With all ten full-attention layers INT8, FP16 scales, zero BF16 primary layers,
and zero persistent BF16 mirrors, repeated 4K/16 passes at mean/max KL
`0.00000235/0.00000638`. Exact mixed 4K/16 rejects at
`0.19038/2.99555`, `88.24%` top-1, and reproduces exactly. Native direct INT8 is
therefore **48.98% worse** than the `0.12779` BF16-reconstruction row for this
per-head format; direct arithmetic is not a universal fidelity repair.

Native llama.cpp full-Q8 improves over hipEngine host group32 on mixed input
(`0.07565` versus `0.28106`, 73.08% lower mean KL), but still rejects. The
primary attribution is prompt sensitivity, not one hidden F16 cache or one
magic integer-dot operation. No group32 or Hadamard native kernel advances from
this result. Retain per-head/group32/Hadamard as screen controls and prioritize
V-preserving or asymmetric K/V variants across multiple mixed/natural prompt
families. AQUA-style cross-layer residual prediction remains a later candidate
because it requires fitted per-layer predictors.

Compact evidence:
[`2026-07-13-w7900-gguf-q8-kv-protocol-arithmetic-isolation.json`](../../benchmarks/results/2026-07-13-w7900-gguf-q8-kv-protocol-arithmetic-isolation.json).

## Phase K1 — Dense paged INT8 K/V

### Implementation status

The core capacity path is landed:

1. **Paged INT8 writer**
   - `paged_kv_write_int8_per_token_head`
   - Input: post-RoPE BF16/FP16 K/V.
   - Per `(row, kv_head, K/V)` max-abs quantization; separate FP16/FP32 scale
     metadata.
   - Dense/uniform `KVLiveSpans` updates.
2. **Grouped-GQA split-K INT8 decode**
   - `paged_attn_decode_int8_gqa_splitk`
   - Direct INT8 K/V loads and scale application.
   - FP32 QK/softmax accumulation and inline V dequantization.
   - No cache-sized INT8-to-BF16 decode workspace.
   - Separate c1 template instantiations cover block-256/head-dim-256 16Q/2KV
     and dense-Qwen3.6/Qwen3.8-27B 24Q/4KV geometries. Both are CPU-reference
     gated; the 24Q/4KV path is additionally confirmed by cached `rocprofv3`
     tracing.
   - The direct consumer remains c1-shaped: it has no row-batched producer or
     reducer. Current packed c>N INT8 therefore reads bounded BF16 mirrors and
     fails closed when a direct no-mirror layout is requested.
3. **Transient exact-prefill bridge**
   - Full-attention prefill uses temporary BF16 oracle K/V, then appends
     retained INT8 plus scales.
   - PARO reuses one layer-local workspace. GGUF chunk-outer execution instead
     retains one oracle pair per INT8 layer until prefill exits; both release
     their transient buffers before decode.
4. **Policy/registry integration**
   - `FixedPagedKVPolicy(storage_dtype="int8_per_token_head")` with
     `scale_dtype="fp16"`, `scale_granularity="per_token_head"`.
   - Dispatch remains keyed by backend/layer/quant/variant.
5. **Memory and layout audits**
   - Fail on persistent BF16 K/V or missing scale metadata.
   - Compact persistent prefill metadata is reusable across chunks.

Representative public wrappers include:

- `qwen35_write_paged_kv_int8_per_token_head_spans(...)`
- `qwen35_write_paged_kv_int8_per_token_head_{prompt,batch}_spans(...)`
- `qwen35_paged_attn_decode_int8_gqa_splitk_spans(...)`
- `qwen35_paged_attn_decode_int8_gqa_splitk_gate_{bf16,fp16}_spans(...)`

### Storage format

```text
K cache: int8 [layers, pages, block_size, kv_heads, head_dim]
V cache: int8 [layers, pages, block_size, kv_heads, head_dim]
K scale: fp16/fp32 [layers, tokens/pages, kv_heads]
V scale: fp16/fp32 [layers, tokens/pages, kv_heads]
spans:   KVLiveSpans(storage_dtype=int8_per_token_head)
```

### Current promotion policy

- BF16 remains the default/supported route.
- INT8 remains explicitly selectable for diagnostics and capacity research,
  with a warning/contract that it is approximate for current Qwen3.6 PARO.
- The exact local Qwen3.8 file `7b2aec...` on gfx1100 is an artifact-scoped
  exception for explicit no-mirror c1 capacity; it does not admit another file
  or backend with the same filename/geometry.
- Short Qwen3.8 c>N INT8 is continuous but mirrored and memory-negative. Do not
  advertise it as an INT8 memory saving.
- Do not advertise usable Qwen3.6/PARO 256K INT8 merely because allocation
  passes.
- Do not add native group32/group64, mixed-cache, or residual-window production
  complexity from the rejected screens.
- A future representation or artifact/backend combination must pass native
  matched-context, memory/no-shadow, and broader natural-task gates before
  default or support status changes.

### Checks for the K1 256K capacity target

The shapes and memory budget below belong to this target. They are not
prerequisites for investigating other layouts or context sizes.

1. Unit quantize/dequantize fixtures, zero-scale and page-boundary cases.
2. Verify attention against the float64 operator reference.
3. Native 512 screen, then 4K/16 transfer, then clean 128K/16 matched context.
4. Multi-prompt natural/functional suite with a scorable BF16 reference.
5. No-shadow memory audit and a 256K row below 24 GiB tracked peak.
6. `rocprofv3` kernel trace proving the intended writer/attention kernels ran.
7. Performance measurement only after correctness; neutral speed is acceptable
   for a genuine capacity feature.

### August K1-CB campaign plan

The [K1-CB campaign](../campaigns/QWEN38-INT8-KV-CONTINUOUS.md) started
from the gfx1100 short mirrored c1->c4 SSE admission/reclaim result. Its
original sequence was:

1. `IKV-C0`: record the then-current file-specific support and fallback
   decisions. For new work, check capabilities rather than file identity;
2. `IKV-C1`: permit compact c>N through a serial c1-per-row
   fallback, including shifted block-table-aware no-mirror prefill;
3. `IKV-C2`: add the true row-batched INT8 split-K producer/reducer;
4. `IKV-C3/C4`: share/model prefill workspace and admit the complete memory
   budget before allocation;
5. `IKV-C5/C6`: close cancellation, grow/shrink, overload/recovery, telemetry,
   complete quality, and capacity;
6. `IKV-C7`: compare BF16/serial/direct economics and promote or reject.

Per-token request extension is not part of the campaign. The allocator retains
request-budget-sized upfront pages in one backing chunk until a separate
pointer-table/chunk-aware ABI is approved.

## Reproduction and evidence map

### Reproduce the K1 comparisons

The llama.cpp C++ harness, its Python driver and the GGUF bridge preserve
legacy `accepted` and `rejected_correctness` readings. Exit zero means the
comparison ran. The PARO and native GGUF scripts can instead exit nonzero on
an old drift limit. Inspect the recorded reason: wrong teacher inputs,
nonfinite logits and an unexpected BF16 mirror still invalidate the relevant
claim. For current checks see [the K1 recipe](TESTING-RECIPES.md#verify-a-new-k1-change).

```bash
# Historical PARO matched-context 128K/16 comparison
HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=$PWD \
python3 scripts/qwen35_paro_int8_kv_quality_sweep.py \
  --model ~/.cache/huggingface/hub/models--shisa-ai--Qwen3.6-35B-A3B-PARO-packed/snapshots/437eba06df05aad71a4dacdcaf3fff70ae1ee8a1 \
  --prompt-lengths 128K --decode-steps 16 --token-id 9707 \
  --max-layers 40 --comparison-mode matched_context \
  --compiler-version-file /tmp/hipengine-w7900-v030/capacity/hipcc-version.txt \
  --require-cached-build --kv-storage int8_per_token_head \
  --json /tmp/hipengine-final-int8-quality-128k-16.json

# Final 256K/128 capacity/layout row
HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=$PWD \
python3 scripts/qwen35_paro_bench.py \
  --model ~/.cache/huggingface/hub/models--shisa-ai--Qwen3.6-35B-A3B-PARO-packed/snapshots/437eba06df05aad71a4dacdcaf3fff70ae1ee8a1 \
  --backend hip_gfx1100 --shared-expert-format packed_paro_w4 \
  --token-id 9707 --prompt-length 262144 --decode-tokens 128 \
  --warmup-decode-tokens 4 --max-layers 40 \
  --compiler-version-file /tmp/hipengine-w7900-v030/capacity/hipcc-version.txt \
  --require-cached-build --attn-aotriton-min-tokens 512 \
  --kv-storage int8_per_token_head --json /tmp/hipengine-final-capacity-256k-128.json

# Historical repeated-token llama.cpp Q8_0-vs-F16 saturation control
HIP_VISIBLE_DEVICES=0 python3 scripts/llamacpp_kv_matched_context.py \
  --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --prompt-token-id 9707 --prompt-length 131072 --decode-steps 16 \
  --ctx-size 131089 --batch-size 4096 --ubatch-size 512 \
  --n-gpu-layers 99 --threads 16 --reference-cache f16 \
  --candidate-cache q8_0 --flash-attn \
  --reference-logits-bin /tmp/llamacpp-f16-reference.bin \
  --json /tmp/llamacpp-q8-vs-f16-export.json

# Exact mixed_v1 4K token file used by native arithmetic isolation
python3 - <<'PY'
from pathlib import Path
from scripts.qwen35_gguf_kv_format_ablation import _fixed_mixed_prompt_tokens
p = Path('/tmp/mixed-v1-4096.tokens')
p.write_text('\n'.join(map(str, _fixed_mixed_prompt_tokens(4096))) + '\n')
PY

# Mixed llama.cpp full-Q8 diagnostic; use --candidate-cache-k/v for K/V-only
HIP_VISIBLE_DEVICES=0 python3 scripts/llamacpp_kv_matched_context.py \
  --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --prompt-token-file /tmp/mixed-v1-4096.tokens \
  --prompt-length 4096 --decode-steps 16 --ctx-size 4113 \
  --batch-size 4096 --ubatch-size 512 --n-gpu-layers 99 --threads 16 \
  --reference-cache f16 --candidate-cache q8_0 --flash-attn \
  --json /tmp/llamacpp-mixed-q8-vs-f16-4k16.json

# Native hipEngine per-head INT8 mixed diagnostic, no BF16 mirror
HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 \
HIPENGINE_GGUF_DECODE_REPACK=1 \
HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED_LONG=1 \
HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-w7900-v030/capacity/hipcc-version.txt \
HIPENGINE_HIPCC_VERSION_FILE=/tmp/hipengine-w7900-v030/capacity/hipcc-version.txt \
PYTHONPATH=$PWD \
python3 scripts/qwen35_gguf_int8_kv_correctness.py \
  --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --prompt-token-file /tmp/mixed-v1-4096.tokens \
  --prompt-lengths 4K --decode-steps 16 --max-sequence-length 131202 \
  --kv-scale-dtype fp16 \
  --compiler-version-file /tmp/hipengine-w7900-v030/capacity/hipcc-version.txt \
  --require-cached-build --require-no-bf16-mirror \
  --json /tmp/hipengine-native-perhead-mixed-4k16.json

# Same-weight hipEngine GGUF bridge
HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=$PWD \
python3 scripts/gguf_llamacpp_matched_context.py \
  --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --llama-reference-json /tmp/llamacpp-q8-vs-f16-export.json \
  --llama-reference-logits /tmp/llamacpp-f16-reference.bin \
  --prompt-token-id 9707 --prompt-length 131072 --decode-steps 16 \
  --max-sequence-length 131089 --backend hip_gfx1100 \
  --compiler-version-file /tmp/hipengine-w7900-v030/capacity/hipcc-version.txt \
  --require-cached-build --json /tmp/hipengine-bf16-vs-llamacpp-f16.json

# Bounded functional check; run with 4096 and 32768
HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=$PWD \
python3 scripts/qwen35_paro_kv_functional_mc.py \
  --suite benchmarks/prompts/kv-int8-long-context-mc.jsonl \
  --context-tokens 32768 --max-layers 40 \
  --compiler-version-file /tmp/hipengine-w7900-v030/capacity/hipcc-version.txt \
  --require-cached-build --kv-storage int8_per_token_head \
  --json /tmp/hipengine-kv-functional-mc-32k.json
```

### Clean native GGUF tail-four closure

The GGUF-only comparison at `c971262f` used therock HIP 7.15 and
kept `tail4_hadamard_group32` explicit. The fixed layout preserves BF16 K/V on
full-attention model layers `3,7,11,15,19,23` and stores layers `27,31,35,39`
as normalized Hadamard-group32 INT8 K/V with FP16 scales.

All 11 committed natural/category/heldout prompts met the old drift limits
at 512/8 (max KL `0.007455`, top-1 100%) and 4K/16 (mean/max KL
`0.0001369/0.009926`, aggregate top-1 `99.47%`, minimum prompt `94.12%`). The
bounded `mixed_v1` 128K/16 row also passes (max KL `5.19e-5`, top-1 100%).
Every layout audit finds six BF16 and four INT8 layers with zero persistent
BF16 mirror/oracle buffers.

At 128K, persistent K/V falls from `2,689,597,440` to `2,185,297,920` bytes
(**-18.75%**) and live owned session memory falls from `24.168` to
`23.698 GiB`. Promotion still rejects on speed and high-water memory:

| Shape | BF16 prefill/decode tok/s | Tail-four prefill/decode tok/s | Delta |
| --- | ---: | ---: | ---: |
| 512/128, 1+3 | `2667.455 / 92.576` | `2635.391 / 95.677` | `-1.20% / +3.35%` |
| 4K/128, 1+3 | `2920.268 / 100.204` | `2900.706 / 99.451` | `-0.67% / -0.75%` |
| 128K/128, one-shot | `1045.362 / 62.631` | `1041.368 / 60.240` | `-0.38% / -3.82%` |

Production mixed prefill allocates and frees `1,075,838,976` bytes, raising
allocator high water from `24.168` to `24.700 GiB`; that byte count is exactly
four BF16 full-attention layer caches, so the attribution is inferred as a
four-layer prefill transient rather than a persistent shadow. A rerun can test
that attribution and the long-context group32 attention cost. The storage
saving alone does not establish a default.

### Artifact index

| Evidence | Artifact |
| --- | --- |
| Final capacity + 128K quality decision | [`2026-07-13-w7900-paro-int8-kv-accuracy-outcome.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-accuracy-outcome.json) |
| Context-length matched sweep + original task blocker | [`2026-07-13-w7900-paro-int8-kv-fidelity-baseline.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-fidelity-baseline.json) |
| Clipping/groupwise/K-V format screen | [`2026-07-13-w7900-paro-kv-format-ablation.json`](../../benchmarks/results/2026-07-13-w7900-paro-kv-format-ablation.json) |
| Mixed layer/head/residual policy transfer | [`2026-07-13-w7900-paro-kv-policy-ablation.json`](../../benchmarks/results/2026-07-13-w7900-paro-kv-policy-ablation.json) |
| Bounded 4K/32K functional choices | [`2026-07-13-w7900-paro-int8-kv-functional-mc.json`](../../benchmarks/results/2026-07-13-w7900-paro-int8-kv-functional-mc.json) |
| llama.cpp Q8_0-vs-F16 + repeatability | [`2026-07-13-w7900-llamacpp-q8-kv-matched-quality.json`](../../benchmarks/results/2026-07-13-w7900-llamacpp-q8-kv-matched-quality.json) |
| Repeated/mixed prompt + native K/V arithmetic isolation | [`2026-07-13-w7900-gguf-q8-kv-protocol-arithmetic-isolation.json`](../../benchmarks/results/2026-07-13-w7900-gguf-q8-kv-protocol-arithmetic-isolation.json) |
| Same-weight hipEngine/llama.cpp GGUF bridge | [`2026-07-13-w7900-gguf-llamacpp-matched-parity.json`](../../benchmarks/results/2026-07-13-w7900-gguf-llamacpp-matched-parity.json) |
| Same-weight hipEngine GGUF Hadamard/KIVI screen | [`2026-07-13-w7900-gguf-int8-kv-external-format-screen.json`](../../benchmarks/results/2026-07-13-w7900-gguf-int8-kv-external-format-screen.json) |
| Native GGUF/PARO tail-four implementation outcome | [`2026-07-14-gfx1100-native-tail4-hadamard-kv-outcome.json`](../../benchmarks/results/2026-07-14-gfx1100-native-tail4-hadamard-kv-outcome.json) |
| Clean current-stack GGUF tail-four quality/perf/memory closure | [`2026-07-15-gfx1100-gguf-tail4-hadamard-clean-gate.json`](../../benchmarks/results/2026-07-15-gfx1100-gguf-tail4-hadamard-clean-gate.json) |
| Dense-27B oracle scope and temporal-tail host screen | [`2026-08-13-qwen36-27b-int8-kv-temporal-tail-screen-blocked.json`](../../benchmarks/results/2026-08-13-qwen36-27b-int8-kv-temporal-tail-screen-blocked.json) |
| Dense-27B native FP32-scale INT8 and 9-BF16/7-INT8 diagnostic outcome | [`2026-08-13-qwen36-27b-int8-kv-fp32-mixed-layer-diagnostic.json`](../../benchmarks/results/2026-08-13-qwen36-27b-int8-kv-fp32-mixed-layer-diagnostic.json) |
| July 12 independent rollout and FP32-scale control | [`2026-07-12-w7900-v030-paro-context-capacity.json`](../../benchmarks/results/2026-07-12-w7900-v030-paro-context-capacity.json) |

Format/policy development tools:

- `scripts/qwen35_paro_int8_kv_quality_sweep.py`
- `scripts/qwen35_paro_kv_format_ablation.py`
- `scripts/qwen35_paro_kv_policy_ablation.py`
- `scripts/qwen35_paro_kv_functional_mc.py`
- `scripts/qwen35_gguf_kv_format_ablation.py`
- `scripts/qwen35_gguf_int8_kv_correctness.py`
- `scripts/qwen35_gguf_q8_format_sweep.py`
- `scripts/llamacpp_kv_matched_context.py` and companion C++ harness
- `scripts/gguf_llamacpp_matched_context.py`

## Phase K2 — FastDMS-derived compact DMS

The complete external-sidecar campaign, exact commands/results, capacity and
speed goals, and ordered production punchlist live in [`DMS.md`](DMS.md).
This section remains the normative KV ABI and backend design.

### Goal

After dense INT8 KV lands, port compact DMS semantics from `~/FastDMS` so the
engine stores and scans fewer live tokens. DMS is the better long-context and
concurrency lever because it reduces `live_counts`, not just bytes per live row.

DMS is model-artifact-dependent. It is not a drop-in policy for arbitrary
models. Schema v1 represents FastDMS' corrected borrowed-query-channel
checkpoint format. Schema v2 represents a separately trained external linear
decision sidecar, including hybrid models whose compact physical-layer map is a
strict subset of runtime layers; ordinary query channels remain intact for this
source. Schema-v2 metadata also binds `prefill_selection_mode`: legacy
`threshold` preserves calibrated decisions, while `exact_budget` treats learned
logits as per-layer/head eviction ranks, preserves the protected window, and
evicts exactly the declared historical CR count with deterministic ties. Both
forms bind exact model and training provenance before DMS rows can be quality
claims. DMS bring-up must use BF16 storage first; the rejected dense
INT8 format is not an assumed quality-safe DMS storage dtype.

### FastDMS reference map

Use `~/FastDMS` as the semantic and optimization reference, but port to
hipEngine's torch-free HIP/plugin design rather than copying Triton/PyTorch
host code directly.

| FastDMS file | What to reuse |
| --- | --- |
| `fastdms/engine/dms.py` | Schema-v1 borrowed-query-channel eviction extraction, alpha scale/offset semantics, and zeroing the borrowed lane. The external schema-v2 decision source is hipEngine-specific and does not zero Q. |
| `fastdms/engine/compact_kv.py` | Compact allocator, per-layer/per-head `base_offsets`, `range_capacity`, `live_counts`, `token_positions`, `evict_mask`, streaming prefill pack, live-count/rank/scatter structure. |
| `fastdms/layers/compact_attention.py` | Fused decode preprocessing, compact append/store, inline Q RoPE option, grouped split-K compact attention, split-block tuning knobs. |
| `fastdms/engine/scheduler.py` | Admission through compact capacity instead of dense pages; releasing dense blocks after pack in non-streaming modes; streaming-pack mode with no dense blocks. |
| `fastdms/models/qwen3.py` | Qwen DMS integration points: extraction from Q, per-layer eviction recorder, fused preprocess eligibility. |
| `~/FastDMS/training/` | Retrofit recipe: neuron zeroing, DMS distillation, target compression ratio, window size, and metadata packaging. |

FastDMS performance evidence to keep in mind:

- Compact DMS was faster than vLLM BF16/FP8 on Llama-3.2-1B and Qwen3-8B in
  the validated c=1/c=8 rows while using much less allocator-visible KV memory.
- The strongest research compression stack was DMS + AQUA + HIGGS at 25.6×
  theoretical KV compression, but HIGGS speed did not hold; FastDMS promoted
  compact DMS without HIGGS/AQUA for the serving path.
- Streaming pack was important because it eliminates a persistent dense KV
  scratch. hipEngine should start with the streaming/no-shadow shape, not a
  sidecar compact cache that still reserves dense pages.

### hipEngine DMS shape

DMS should register as a retention-topology component and compact attention
kernel family inside the common `KVCacheBackend` contract. Start with BF16 to
isolate compaction semantics; compressed payloads are independently gated codec
compositions over the same topology and scheduler:

```python
backend = KVBackendRegistry.resolve(
    topology="dms_compact", hot_codec="bf16", target_cr=4 or 8, window_size=256)

# Eventual shape, only after a replacement representation passes its own
# dense/native gates (current per-token/head INT8 is artifact-specific):
backend = KVBackendRegistry.resolve(
    topology="dms_compact", hot_codec="int8_per_token_head",
    target_cr=4 or 8, window_size=256)
```

Core metadata is already aligned with `KVLiveSpans`:

```text
base_offsets    [rows, layers, kv_heads] int32
live_counts     [rows, layers, kv_heads] int32
range_capacity  [rows, layers, kv_heads] int32 (backend-owned)
token_positions [rows, layers, kv_heads, max_live] int32
evict_mask      [rows, layers, kv_heads, max_live] bool
storage_view    backend layout key + stable payload/codec plane views
span_role       prefill | decode | verify_chain | verify_tree
```

### Bring-up sequence

1. **DMS metadata and training checkpoint gate**
   - Keep schema-v1 corrected borrowed-channel metadata byte-compatible and
     fail-closed.
   - Schema v2 requires `decision_source=external_linear_sidecar_v1`, exact GGUF
     and sidecar SHA-256 values, explicit physical full-attention layer IDs,
     hidden-stage identity, canonical BF16 tensor names/shapes, and immutable
     data/trainer/FastDMS provenance.
   - Require explicit metadata; no silent DMS on an ordinary checkpoint.
   - Train or import a real model-bound decision artifact before any quality
     claim. Synthetic metadata remains fixture-only.
   - The default-off exact-GGUF capture owner streams one checksummed NPZ shard
     per bounded full-attention chunk: BF16-bit normalized pre-Q hidden rows,
     FP32 post-head-norm/RoPE Q/K by default, positions/tokens, and final-row
     teacher top-K/logsumexp. It validates tokenizer/data provenance and rejects
     the evaluation-only mtp-bench source.
   - The label builder reconstructs dense causal GQA probabilities from Q/K,
     accumulates future key-use only after the grace window, and ranks each
     layer/KV head independently. The target CR applies to eligible history:
     retain the protected window plus `ceil(eligible/CR)` historical keys. Exact
     budgets use deterministic `(score, position)` ties; protected-window labels
     must remain zero. CPU
     FP64 is normative and a tiled deterministic ROCm/PyTorch path is the
     practical corpus builder.
   - The offline trainer owns only `[compact_layers,kv_heads,hidden]` weights and
     `[compact_layers,kv_heads]` biases. BCE plus a per-head budget penalty,
     deterministic epoch/token order, sidecar-only AdamW checkpoints, and
     validation by layer/head/category/context feed a byte-stable BF16
     safetensors export and schema-v2 metadata. Base GGUF weights never enter the
     optimizer or checkpoint.
   - Torch-free replay loads raw BF16 sidecar tensors, projects the captured
     hidden stage without changing Q, calibrates diagnostic thresholds on
     train-only rows, and reports no-evict/CR2/CR4/CR8 validation compression,
     precision/recall, layer/head/category/context slices, suppressed protected
     decisions, and deterministic repeats. Capture-only replay marks dense-vs-
     masked logit quality unavailable until exact runtime replay supplies it.
   - Runtime resolution is a Qwen model-plugin capability plus the registered
     `dms_decision_source/bf16/external_linear_sidecar_v1` primitive. The
     torch-free source maps physical→compact layers, preserves Q, and feeds
     host/device pack/append through scheduler-owned transactions. Prefix and
     speculative roles fail closed. The device path journals only the request's
     compact extents and restores K/V/position/eviction bytes, metadata, and
     counters after post-mutation failure; it does not retain a dense shadow.
2. **Compact backend and admission**
   - Add the DMS topology's allocator-visible compact pool/extent plans,
     storage views, and registered kernel bundle.
   - Return atomic claims for every per-layer/head payload and metadata plane,
     fragmentation/growth credit, and workspace—not logical context length.
   - Add no-evict and forced-stride diagnostic modes only for testing the
     compact allocator/kernels; they are not quality claims.
3. **Streaming prefill pack**
   - Port FastDMS' count/rank/scatter structure to HIP.
   - For `exact_budget`, project logits on device, rank independently per
     layer/head, preserve the protected window, write the exact decision mask
     back to the device pack owner, and verify device/host live-count parity.
     The correctness-first implementation may rank on host; production must
     replace that D2H/H2D control round trip with bounded device selection.
   - Pack surviving K/V directly into compact BF16 storage first; introduce a
     compressed store only after dense/native fidelity passes.
   - Do not retain a second dense BF16 K/V arena after pack.
4. **Decode append/preprocess**
   - Port fused Q/K RoPE + DMS decision extraction + compact store.
   - Schema v1 zeros the borrowed query decision lane before attention, matching
     FastDMS. Schema v2 projects its declared normalized hidden input through
     the external sidecar and preserves every ordinary Q channel.
   - Update `live_counts`, `token_positions`, and `evict_mask` transactionally.
5. **Compact grouped split-K attention**
   - Port compact decode over variable `live_counts`.
   - Reuse the grouped-GQA lesson: scan each KV stream once for all Q heads that
     share it when split geometry makes reuse worthwhile.
   - Tune block-N/split caps only after correctness fixtures pass.
6. **Common scheduler and c=N integration**
   - Start c=1, then c=2/4/8 after dense batched spans are green.
   - Reuse the C2 scheduler, request lifecycle, resource ledger, and backend
     conformance suite unchanged. Continuous batching accounts actual compact
     live rows through backend claims/deltas; it is not reimplemented for DMS.
   - Prefix cache should be disabled initially or implemented as per-sequence
     eviction overlays; do not share evicted prefix pages blindly.
7. **Speculative decode compatibility**
   - DMS writes must obey existing KV transaction semantics. Verify rows write
     scratch/journal spans and commit only accepted rows.

### DMS acceptance gates

Correctness/quality:

- DMS-off/no-evict compact mode equals dense reference.
- For DMS-on, measure drift against no-evict/full-KV. Require long-context
  retrieval and applicable model-quality checks for promotion.
- Add a longer PPL/logit-distillation smoke for the DMS-retrofitted checkpoint;
  record token-match/KLD over scored decode tokens like FastDMS did.
- Forced accept/reject speculative fixtures remain isolated from canonical KV.

Capacity:

- Report logical context length, average and max `live_counts`, target vs actual
  compression ratio, compact KV bytes, scale metadata bytes, and allocator peak.
- DMS rows must demonstrate allocator-visible savings, not only masked attention
  over a dense pool.

Performance:

- Compare against dense BF16 and dense INT8 at 128K and 256K.
- Record producer, split-reduce, store/pack, and scheduler/admission time shares.
- Do not promote if compact attention is slower without a compensating capacity
  objective clearly stated.

Soak/stability:

- Include a c=1 long-context soak and a c=8 serving-shaped soak once c=N support
  is available.
- Enable debug checks for early development: bounds, monotonic positions, live
  count ≤ capacity, no negative slot mappings, and no stale `evict_mask` entries.

C2-7 host/backend implementation status: schema-v1 borrowed-channel metadata
remains strict and fingerprint-compatible; schema v2 now adds a fail-closed
external BF16 linear-sidecar contract with exact GGUF/sidecar hashes, hybrid
physical-layer mapping, tensor-header validation, and training provenance. The
registered CPU-reference decision primitive, Qwen plugin capability, exact-stage
GGUF collector, and transactional host/device compact bridge are implemented.
The correctness-first device journal snapshots request-owned compact extents to
host transaction scratch and restores every plane byte-for-byte; integrated
GGUF compact serving and its resource/SLO gate remain open.
Atomic compact extents, no-shadow streaming pack, transactional decode metadata,
grouped CPU attention, common c1-c32 scheduling, pressure/fragmentation/drain,
and a fixture-qualified INT8 codec are implemented. A real external BF16 sidecar
now exists for exact Qwen3.8-27B Q4_K_M SHA `7e78da5d...fe169`: CR2 passes
broad 768-token category-heldouts at max KL `0.009691`, 100% top-1, and
1.54293x total live-cell compression, while CR4/CR8 are rejected at max KL
`0.08908/0.24993`. The full repository category+heldout suite also passes but is
inside the protected window. This is **trained candidate complete; product gate
open**: quality replay retains a dense shadow, and integrated allocator savings,
serving lifecycle/soak/profiler/SLO gates remain open. Dense paging stays default;
do not package metadata beside the GGUF. Evidence:
[`CR2 trained candidate`](../../benchmarks/results/2026-08-23-qwen38-external-dms-cr2-trained-candidate.json).

## Later research: AQUA, HIGGS, TurboQuant-style int4

These are deliberately after dense INT8 and DMS:

| Technique | Current decision | Reason |
| --- | --- | --- |
| AQUA-KV | Research after DMS | FastDMS found it was not required for best FP8+DMS serving quality. It may help if we revisit 4-bit storage. |
| HIGGS 4-bit KV | Defer | Best FastDMS work reached about 50% BF16/FP8 speed on PRO 6000; RDNA3 LUT/Hadamard cost is unlikely to be better. |
| TurboQuant/int4 KV | Optional comparator | Useful if users need maximum capacity, but vLLM/FastDMS evidence showed 4-bit KV can be slower and worse quality than DMS FP8/INT8. |

## Immediate punchlist

1. [x] Land dense per-token/head INT8 storage, writer, grouped-GQA split-K
   decode, scale metadata, and `KVLiveSpans` policy plumbing.
2. [x] Add no-shadow/missing-scale memory audits.
3. [x] Remove persistent full-prompt prefill I/O buffers, release phase scratch,
   reuse AOTriton query scratch, and compact the persistent block table.
4. [x] Re-run clean 256K/128 capacity: tracked `22.971 GiB`, sampled
   `21.041 GiB`, retained K/V `2.708 GB`, no BF16 shadow.
5. [x] Add intrinsic BF16-reference-token matched-context instrumentation and
   run 512/4K/32K/128K Qwen3.6 gates; current INT8 rejects at every length.
6. [x] Screen clipping, group16/32/64, K/V-mixed, selective BF16
   layers/heads, and sink/recent residual policies; reject production work after
   all candidates fail 4K transfer within budget.
7. [x] Add exact llama.cpp F16/Q8_0 calibration and F16 repeatability control.
8. [x] Add same-Q4_K_M llama.cpp-F16-to-hipEngine-BF16 bridge; localize the
   cross-engine aggregate discrepancy to prompt-final bulk prefill.
9. [x] Replace the unscorable free-generation smoke with reference-qualified
   4K/32K restricted-choice diagnostics; retain the one observed 4K regression
   and the 3/3 qualified 32K non-regression as partial evidence.
10. [x] Add exact mixed-token llama.cpp/native-hipEngine controls plus Q8 K-only
    and V-only isolation; reclassify repeated-token Q8 passes as saturation
    controls after mixed 4K rejection.
11. [ ] Resolve hipEngine-GGUF versus llama.cpp prompt-final prefill parity on
    natural and repeated prompts before using cross-engine logits as an oracle.
12. [ ] Establish a broader, scorable BF16 natural-prompt baseline for PARO;
    current restricted-choice coverage is only 2/5 at 4K and 3/5 at 32K.
13. [ ] Screen V-preserving/asymmetric K/V candidates—including Hadamard or
    finer-group K with higher-precision V—across multiple fixed mixed/natural
    prompts before implementing another native storage contract.
14. [ ] Stream/remove the transient BF16 INT8-prefill oracle only as additional
    capacity work; do not confuse this with a fidelity fix. Substantially
    advanced by `IKV-C3` (`117ca5cab`, `7444dd705`): the oracle is now one shared
    pair per session, rebound per INT8 layer and reused across chunks, instead
    of one pair per round, worth 0.438 GiB of tracked peak at every multi-chunk
    length. Full removal is
    still open; note the repair also means the withdrawn 54,272 server ceiling
    was measured on the cheaper pre-repair route.
15. [x] Complete `IKV-C0`: integrate the divergent Qwen3.8 branches and add
    fail-closed artifact/backend/target/quant/layout/scale capability identity.
16. [x] Complete `IKV-C1`: no-mirror c2/c4 through a declared serial c1-per-row
    fallback with shifted block-table prefill and zero BF16 shadow. Qualified
    and admitted on 2026-08-16 (`max_serial_resident_rows` 4,
    `persistent_bf16_mirror` false).
17. [x] Complete `IKV-C2`: register and trace row-batched 24Q/4KV/D256 INT8
    split-K attention plus row-batched gated reduction. Completed and promoted
    to physical c4 on the W7900 gfx1100 Qwen3.8-27B artifact on 2026-09-11; the
    committed `rocprofv3` ownership trace shows one batch producer plus one
    strided reducer launch for all four rows.
18. [ ] Complete `IKV-C3/C4`: shared prefill ownership and complete admission
    accounting for KV, scales, mirrors, workspace, oracle, graphs, and reserve.
    The `IKV-C3` half landed and was promoted to the default path on 2026-09-11:
    `117ca5cab` gave the packed INT8 prefill one shared BF16 oracle pair per
    session (global row space, per-layer rebind, fails closed on non-slot-stable
    rounds and non-shared plans), and `7444dd705` promoted the layer-outer
    executor after same-host A/B at 1K/2K/4K/8K showed wall parity within a 1.5%
    noise floor, identical generated IDs, and 0.438 GiB lower tracked peak at
    every multi-chunk length. `IKV-C3`'s c2/c4 memory-positive gate and all of
    `IKV-C4` remain open.
19. [ ] Complete `IKV-C5/C6`: cancellation, compaction, grow/shrink,
    overload/recovery, explicit direct-vs-mirror telemetry, and artifact-scoped
    quality/capacity matrices.
20. [ ] Complete `IKV-C7`: compare BF16/serial/direct economics, publish the
    retained decision, and remove the mirrored seam when safe.
21. [x] Port FastDMS metadata/compact allocator semantics and train/import a
    matching DMS retrofit before any DMS quality claim. Exact Qwen3.8 external
    CR2 candidate passes the outer quality floor; product serving remains open.
22. [ ] Port DMS streaming pack/compact decode and combine DMS with a
    quality-admitted storage dtype; do not assume current dense INT8 is that
    dtype.
