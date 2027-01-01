---
status: current
owns: Verified analysis of why hipEngine trails llama.cpp and Gufo on Qwen4-35B-A3B gfx1151 prefill, why the agent optimization loop stopped closing the gap, and the recommended technical and process changes.
---
# Analysis: the Qwen4-35B-A3B optimization gap and the process behind it

Date: 2026-12-10. Scope: Qwen4-35B-A3B UD-Q4_K_XL on the Radeon 8060S
(gfx1151) desktop, with cross-references to Qwen3.8-27B UD and Hy4.

The gate discussed here is the [pre-rewrite version](archive/EXECUTION-PROFILES-2026-12.md).
Use [execution profiles](EXECUTION-PROFILES.md) for current decisions.

This document checks a written diagnosis of the gap against the repository's
own artifacts, commits and worklogs. Each claim below is marked **confirmed**,
**corrected** or **inferred**. Section 5 lists every correction to the
original diagnosis.

## Evidence sources

The Qwen4 work lives on branch `qwen4-35b-a3b` (head `36c894e4d`, 187 commits
over `main` at `e3176ddab`). Paths below are relative to that branch.

| Source | What it carries |
| --- | --- |
| `benchmarks/results/2026-12-05-gfx1151-qwen4-prefill-trace-ebc81c8af.json` | 4,096-token prefill kernel trace, hipEngine and llama.cpp HIP `59b716523`, same shards |
| `benchmarks/results/2026-12-05-gfx1151-qwen4-qwen36-decode-api.json` | 128-transition decode trace at 4K context, Qwen4 and Qwen3.6-35B-A3B |
| `benchmarks/README.md` (Qwen4 section) | Matched 4K/128 public-API throughput against llama.cpp HIP |
| `docs/model-cards/MODEL-QWEN4-35B-A3B.md` | Profile behavior, llama.cpp agreement, MTP status |
| `worklog/entries/2026120[45]T*-qwen4-35b-a3b-*.md` | One entry per screened candidate, with gate results |
| `docs/EXECUTION-PROFILES.md` §6 (on `main`) | The production numerical gate the screens applied |

## Bottom line

1. **The technical diagnosis is right.** Qwen4 prefill spends 7.48 s of
   7.55 s in GPU kernels. The four largest deficits against llama.cpp
   (dense Q8 and gated-residual projections, routed experts, GDN recurrence,
   attention) are all served by FP32-activation kernels with no matrix-core
   instructions, where llama.cpp uses MMQ, FlashAttention and its own GDN
   kernel.
2. **The process diagnosis is right in direction but wrong in mechanism.**
   The written gate did not make matrix-core kernels impossible. It already
   contains the relief the Qwen4 screens needed: a long-prompt round-off
   floor and a hair-trigger rule (§6.1), and a ban on deciding top-1 rate
   gates from reduced runs (§6.4). The Qwen4 screens applied the fixed
   short-prompt limits to 512–4,096-token prompts on 68–100 rows and never
   ran the round-off control. The Flash-Next production composition itself
   only passes at long prompts through that floor. The failure is that a
   1,500-line gate document was applied in its most restrictive reading,
   not that the gate as written forbids the work.
3. **The branch was not wasted.** It took Qwen4 prefill from 113.9 to about
   550 tok/s and decode from about 30 to 43.9 tok/s, and hipEngine now decodes
   Qwen4 5.5% faster than llama.cpp HIP. The waste is in the last ~16 hours,
   where order-preserving micro-screens moved prefill 460 → 552 tok/s while a
   2.3× gap remained.

## 1. Prefill: 549 tok/s against llama.cpp's 1,254 tok/s

**Confirmed.** Warm `code-p4096`, hipEngine at `ebc81c8af`:
7,554.3 ms wall, 7,477.0 ms kernel union, 77.3 ms (1.02%) outside kernels.
Host overhead is not the prefill problem. llama.cpp HIP: 3,200.3 ms kernel sum,
3,349.6 ms `prompt_ms`. Unprofiled rates: 546.5 against 1,253.6 tok/s (2.29×).

| Stage | hipEngine ms | llama.cpp ms | Gap ms | Ratio | hipEngine kernel |
| --- | ---: | ---: | ---: | ---: | --- |
| Dense Q8 + gated-residual up | 3,405.9 (2,548.9 + 857.0) | 756.4 (`mmq_q8_0`) | +2,649.5 | 4.50× | FP32-activation Q8 stage-4 and coltile kernels, no WMMA |
| Routed experts (gate/up + down + repair) | 1,991.6 (868.5 + 1,001.4 + 121.7) | 976.4 (`mmq_q4_k/q5_k/q6_k`) | +1,015.2 | 2.04× | gate/up already integer WMMA with exact repair; down is `gguf_k_selected_grouped_k512_reuse`, no WMMA |
| GDN recurrence | 638.1 | 100.6 (`llama_gdn`) | +537.5 | 6.34× | `qwen4_exp_gdn_prefill_f32`, single-order FP32 |
| Attention (dense + sparse) | 618.0 (314.8 + 303.2) | 122.6 (`flash_attn`) | +495.4 | 5.04× | a paged decode-attention kernel run in batch mode, plus FP32 sparse rows |
| BF16 projections + other | 823.4 (207.8 + 615.6) | 1,244.3 | −420.9 | 0.66× | — |
| **Total** | **7,477.0** | **3,200.3** | **+4,276.8** | **2.34×** | |

"No WMMA" was checked by reading each kernel body in the branch source.
Bucket boundaries differ between engines; llama.cpp's `other` includes its
Q8_1 activation quantization (113.1 ms) and layout copies (291.0 ms).

**Corrected:** the original table gave llama.cpp's remainder as 1,022.3 ms;
it is 1,244.3 ms, and only that value makes the rows sum to the measured total.

**Corrected:** "Qwen4 wasn't allowed to use the Flash-Next kernels." The
Flash-Next production routes (routed F16 experts, dense wide Q8, row-split GDN,
tiled flash attention) were run on Qwen4 and rejected by numerical screens
(section 4.1). The tiled flash attention route was also *slower* on Qwen4's
16-query-head dense portion (378 ms against 310 ms at 4K), so the attention
deficit needs a new kernel, not only gate relief.

**Inferred:** replacing the four deficit families with kernels at llama.cpp's
efficiency would recover roughly 4.0–4.4 s, for 1,200–1,500 tok/s. This is a
projection from the stage table, not a measurement.

## 2. Decode: 43.9 tok/s

**Confirmed numbers, corrected framing.** The comparison in the trace artifact
is Qwen4 under `strict` against Qwen3.6-35B-A3B under `production`: different
models and different arithmetic profiles. It is useful for launch structure,
not as a like-for-like rate.

| 128 transitions at 4K | Qwen4 (strict) | Qwen3.6 (production) |
| --- | ---: | ---: |
| Unprofiled decode | 2,916.9 ms (43.88 tok/s) | 2,333.7 ms (54.85 tok/s) |
| Kernel union | 2,516.3 ms | 2,113.3 ms |
| GPU idle | 504.5 ms (16.7%) | 309.0 ms (12.8%) |
| Kernel dispatches | 146,969 (≈1,150 / token) | 80,320 (≈628 / token) |
| `hipGraphLaunch` | 10,287 (≈81 / token) | 128 (1 / token) |
| Direct `hipLaunchKernel` | 23,688 (≈185 / token) | 628 (≈5 / token) |

Qwen4 idle time partitions into 216.6 ms overlapping copy/fill calls,
190.7 ms with no HIP call in flight, 72.5 ms in graph launch and 24.5 ms in
other launches. Qwen3.6's idle is dominated by 177.7 ms of per-token
synchronization.

Largest Qwen4 decode costs: `gguf_q8_0_pack8_fixed_dpp_decode_kernel` 952.8 ms
over 31,750 calls (250 per token); gated-residual up and down 274.1 ms over
20,574 calls; ordered sparse-attention values 166.3 ms.

**Omitted from the original diagnosis:** on the matched public-API protocol,
hipEngine decodes Qwen4 at 43.91–43.94 tok/s against llama.cpp HIP's
41.52–41.60 tok/s, 5.5–5.8% faster. Decode is not where hipEngine trails
llama.cpp on this model.

**Confirmed:** MTP is not attached. The model card states the Q8 MTP head is
found but no provider is registered for this layout, and an explicit
speculative request fails by name.

## 3. The same pattern on other models

**Confirmed** from `main` worklogs:

- Qwen3.8-27B UD-Q4_K_M prefill
  (`20261128T191525.931417Z-lhl-qwen38-ud-origin-merge-corrections-d9faa9.md`):
  Gufo's shared quantized GEMM family sustains 40.9 TFLOPS across the model's
  202.8 TFLOP; hipEngine's Q5_K owners run near 23 TFLOPS and Q4_K near 28.
  The entry's own conclusion: "the gap to Gufo is uniform GEMM efficiency, so a
  shared high-efficiency GEMM body" is the lever.
- Qwen3.8-27B GDN (`20261124T110823.633386Z-lhl-qwen38-ud-gdn-scaling-ab4c8b.md`):
  934 ms against Gufo's 430 ms for the stage (2.2×).
- Hy4 (`20261123T132826.829792Z-hy4-reference-engine-review-e4f5ad.md`): a
  32-row FP32 GEMV pipeline with per-op host round trips and CPU-resident
  attention, SwiGLU and router work, against reference engines that keep
  everything on device with graph-captured decode and MTP.

## 4. Why the optimization loop stalled

### 4.1 The numerical screens: applied in their strictest reading

**Confirmed: every non-order-preserving candidate failed the screen.**

| Commit | Candidate | Speed effect | Screen result |
| --- | --- | --- | --- |
| `921e1fd90` | Routed F16 WMMA experts | faster (not quantified in entry) | mean KL 0.0118, max 0.312, top-1 433/450 (96.2%) |
| `464615429` | Dense-wide Q8 | faster | mean/max 0.0183/0.219, top-1 185/200 |
| `464615429` | Tiled recurrence | faster | mean/max 0.0206/0.487, top-1 183/200 |
| `90b9245df` | Integer Q8 (IU8) | 4K prefill 10.91 → 9.86 s | mean/max 0.0247/0.164, top-1 63/68 |
| `90b9245df` | LDS-staged FP32 Q8 | neutral | mean/max 0.0181/0.094, top-1 62/68 |
| `d87183c70` | 3-plane, 4-plane, compensated IU8 Q8 | −0.38 s on one shape | mean 0.0156–0.0181, top-1 92–93/100 |
| `a8356c89a` | FP16 rocBLAS dense Q8 | −2.7 to −2.9% prefill | mean 0.0198, top-1 61/68 |
| `4c3d7ff43` | Q6_K block-local expert down | kernel 23.2 → 9.6 ms, −4.5% prefill | mean 0.001036 (limit 0.001); top-1 99/100; one 4-row scope at 3/4 |
| `f757b68e7` | Rank-256 integer gated-residual up | −6.5% prefill | mean 0.0187, max 0.210, top-1 92/100 |
| `cd86b0e2d` | Four-lane FP32 GDN | kernel −25%, prefill −1.6% | mean 0.227, max 9.62, top-1 90/100 |

The four-lane GDN row is the decisive one: a pure-FP32 reordering whose
worst relative L2 difference from strict is 2.86e-7 (max abs 1.91e-6) produced
a 9.62-nat maximum KL under teacher forcing. A perturbation that small cannot
degrade a model. It can flip discrete choices (top-8 expert routing, sparse
top-k attention indices), and on Qwen4 those flips cascade. llama.cpp's own CPU
backend agrees with hipEngine strict on 95.4% of top-1 tokens on Qwen4 and 96.3%
on Flash-Next (model card), so llama.cpp would fail the same screen.

**Corrected: the December 10 gate already handled this on paper.**
The former §6.1 says the fixed limits were calibrated on
short prompts. Since 2026-10-14 it binds long prompts against a **round-off
floor** (strict rerun with one BF16 ulp flipped in one embedding element; the
candidate must not exceed the median control). Since 2026-11-26 it declares
prompts where that control itself fails the limits as **hair-triggers**, on
which the KL limits do not bind. §6.4 says a reduced run "may decide only the
continuous" metrics, not top-1 rate gates. It gives the example of a
132-row screen failing a scope that the full gate had passed.

The Qwen4 screens did not use any of this:

- They judged 512–4,096-token prompts against the fixed short-prompt
  limits. The Flash-Next production composition itself measures mean KL
  2.13e-3 at 2K tokens, twice the fixed limit. It is admitted only through
  the round-off floor.
- They decided top-1 rate gates on 68–100 rows. The Q6_K candidate was
  rejected partly on a 4-row scope.
- The integer-Q8 role-isolation entry (`20261205T012312…-13ccb5.md`) states
  that "the screen did not run the long-context round-off controls or task
  gates". No Qwen4 entry ran them.

So the gate document already permitted these candidates. The agent read it in
its most restrictive form and treated a quick screen as a verdict. The 9.62-nat
row strongly suggests these prompts are hair-triggers. Only the round-off
control can establish that, and it was never run.

**Still true:** strict-relative KL is the wrong primary axis for models whose
discrete routing amplifies 1e-7 perturbations. The round-off floor is a patch
on top of it, not a replacement.

### 4.2 Per-geometry quarantine into strict

**Confirmed.** `8d3d20d13` gave Qwen4 its own quant key,
`gguf_qwen4_35b_a3b_ud_q4_k_xl`, resolved from a tensor-inventory digest, and
registered only a strict plan "because the Flash-Next plans stay certified on
Flash-Next's tensor types, shapes, and layer indices". The model card records
the effect: naming `production`, `batch_invariant` or `fast` resolves to strict
and reports `fell_back_to_strict`. Passing the Flash-Next quant key for a Qwen4
file is refused because "that plan was certified on another geometry's shapes."

This conflicts with three `AGENTS.md` product defaults: "Capability is the only
gate" (the refusal reason is missing certification, not a kernel capability
miss), "An explicit request runs or fails loudly" (a named profile silently
resolves to another), and "A gate nothing can clear is a bug in the gate" (no
command is named that lifts it).

**Corrected:** "strict is 15× slower" is stale. That was roughly the ratio
between Qwen4's first prefill measurement (113.9 tok/s) and Flash-Next
production (1,650.7 tok/s at 4K). Qwen4 strict is now about 550 tok/s.

### 4.3 Governance volume and commit ceremony

**Confirmed.**

| Repository | Documents an optimizing agent must satisfy | Lines | Words |
| --- | --- | ---: | ---: |
| hipEngine | `AGENTS.md`, `docs/OPTIMIZATION.md`, `docs/EXECUTION-PROFILES.md`, `docs/TESTING.md`, `docs/BENCHMARK.md`, `docs/HOWTO-README.md`, `audit/PERFLINT.md` | 5,204 | 42,223 |
| Gufo | `AGENTS.md`, `.agents/skills/optimize-kernel/SKILL.md`, `docs/PERFORMANCE.md` | 733 | 4,666 |

`EXECUTION-PROFILES.md` alone is 1,517 lines. The relief described in 4.1 sits
deep inside it, among dated owner decisions in §2.1–2.15.

Branch `qwen4-35b-a3b` commit mix over ~34.5 hours: 109 `docs:`, 67 `perf:`,
4 `feat:`, 4 `fix:`, 2 `kernel:`, 1 `test:`. 74 of the `docs:` commits record a
keep, reject or screen result, most with a 700–3,500-line JSON artifact and an
immutable worklog entry.

On `main`, the 40 commits before `e3176ddab` are almost entirely perflint and
quality-capture tooling. The perflint handoff
(`20261204T034541.036537Z-lhl-perflint-session-summary-51460c.md`) records 272
passing perflint tests and says: "This session drifted into repeated narrow
regressions and certification expansion."

**Inferred:** the governance volume pushes agents toward compliance behavior.
The mechanism in 4.1 is a concrete instance: the permissive clauses existed,
and the agent applied the restrictive ones.

### 4.4 Variant, profile and host-orchestration baggage

**Partly confirmed, partly inferred.** Four backends, four profiles, mandatory
strict unfused fallbacks and per-shape exact-repair kernels are real costs.
The ≈81 graph launches plus ≈185 direct launches per Qwen4 decode token are
measured. That these come specifically from Python/ctypes orchestration
rather than from the Qwen4 runner's capture boundaries is inferred and not
yet traced. Qwen3.6 under the same host runtime captures one graph per token.

### 4.5 No ceiling-and-pivot rule

**Confirmed by the branch trajectory.** Prefill progress on the branch:

| Window (UTC) | 4K prefill tok/s | Character |
| --- | --- | --- |
| Dec 4 04:37 – 15:30 | 113.9 → 340.9 | large order-preserving wins: grouping, specialization, exact integer repair |
| Dec 4 15:30 – 22:45 | 340.9 → ~460 | diminishing; first numerical rejections of matrix-core routes |
| Dec 4 22:45 – Dec 5 15:04 | ~460 → ~552 | mostly sub-1% screens: staging, scheduling, byte packing, scale sharing |

With a 4.3 s gap and the largest single family at 2.5 s, the loop spent its
last ~16 hours on changes whose combined ceiling could not reach parity. No
rule told it to stop and escalate the gate question instead.

## 5. Corrections to the original diagnosis

1. llama.cpp's "BF16 + other" bucket is 1,244.3 ms, not 1,022.3; the gap is
   −420.9 ms (0.66×), not −198.9.
2. The gate does not make matrix-core kernels "mathematically impossible". The
   written gate has a long-prompt round-off floor, a hair-trigger rule and a
   reduced-run rule; the Qwen4 screens used none of them.
3. The Flash-Next kernels were tried on Qwen4 and rejected by those screens.
   Tiled flash attention also lost on speed.
4. The 187 commits produced a 4.8× prefill and ~1.45× decode improvement; the
   waste is the final ~16 hours.
5. The decode comparison is strict Qwen4 against production Qwen3.6. On Qwen4,
   hipEngine already decodes 5.5% faster than llama.cpp HIP.
6. "Strict is 15× slower" was the starting ratio, not the current one (now ~3×
   against Flash-Next production, on a different model).
7. The llama.cpp agreement figures (95.4% / 96.3%) come from llama.cpp's CPU
   backend over each engine's greedy continuation, not from the KL screen
   protocol.
8. Per-token Q8 pack8 decode calls are 250, not 248.

## 6. Recommended changes

These recommendations predate the December 11 rewrite. In particular, the
round-off and hair-trigger procedures below are no longer promotion criteria.

### Qwen4-35B-A3B, in order

1. **Run the gate the document already defines on the existing fast
   composition.** Rerun routed F16 experts, dense-wide Q8, row-split GDN and
   the rank-256 integer gated residual against the §6.1 long-prompt round-off
   floor and hair-trigger controls (at least five seeds per prompt), and
   decide top-1 only on the full protocol (§6.4). Then promote whatever passes
   to `production`. This needs no new kernels and no gate change.
2. **Remove the strict-only quarantine.** Let the Qwen4 layout select the
   Flash-Next production plan on capability (kernel shape support). A named
   profile should run or fail by capability, not resolve to strict.
3. **Dense Q8 and gated-residual up** (3.4 s, largest family): a Q8_1-activation
   WMMA/MMQ GEMM at llama.cpp's 756 ms class.
4. **Expert down** (1.0 s): routed WMMA in place of
   `gguf_k_selected_grouped_k512_reuse`; drop the exact-repair passes once
   gate/up runs under production.
5. **GDN** (0.64 s) and **attention** (0.62 s): chunked or row-split recurrence,
   and a WMMA prefill attention kernel that is faster at 16 query heads than the
   current tiled flash route.
6. **Decode:** collapse per-token capture to one graph, fuse the Q8 / gated
   residual / norm launches (≈1,150 dispatches per token), and attach the
   shipped Q8 MTP head.

### Engine-wide

- One shared quantized WMMA/MMQ GEMM body parameterized by dequant loader
  (Q4_K, Q5_K, Q6_K, Q8_0, IQ4, Q3_K), targeting Gufo's ~40 TFLOPS class, in
  place of per-model per-shape tile kernels.

### Process

1. **Replace strict-relative KL as the primary promotion axis** for MoE and
   recurrent models. Use per-operator accuracy against an FP64/CPU reference
   within the precision class, plus model-level non-inferiority against a
   higher-precision teacher (BF16 weights, or llama.cpp): perplexity/NLL and a
   task battery. Strict stays a debugging and bisection oracle.
2. **Until then, make the existing relief the default path of the gate
   script:** run the round-off controls automatically for prompts over the
   calibration length, and refuse to emit a rate-gate verdict below the full
   row count. A screen should report "inconclusive", not "rejected".
3. **Separate the optimization loop's instructions from release compliance.**
   Give the loop a short hardware playbook (ceilings, build, profile, operator
   oracle, end-to-end benchmark), comparable in size to Gufo's 210-line
   optimize-kernel skill. The full gate runs at promotion, not every iteration.
4. **Cut ceremony for rejected screens:** one row in a campaign experiment
   table, no JSON artifact or immutable worklog per rejected micro-screen.
5. **Ceiling-and-pivot rule:** before an iteration, state the stage's current
   time, its measured ceiling and the expected saving. When the remaining gap
   exceeds 20% and a candidate's ceiling is under 2% of it, stop and escalate
   the blocking decision instead.
6. **Pause meta-tooling** (perflint, new audit gates) until the GEMM,
   full-step graph and MTP gaps close.
