# Archived hipEngine Benchmark Rollup

This file preserves the benchmark notebook that occupied
`benchmarks/README.md` through 2026-07-10. It contains superseded, diagnostic,
blocked, and retained rows accumulated under different protocols. Do not use a
row from this file as a topline without following its artifact and rechecking
the promotion rules in [`docs/BENCHMARK.md`](../docs/BENCHMARK.md).

The operational scoreboard, platform freshness index, reproduction commands,
and root README export blocks are in [`benchmarks/README.md`](README.md).

## Qwen4-35B-A3B optimization history

These earlier hipEngine-only runs used Qwen4-35B-A3B UD-Q4_K_XL on the Radeon 8060S desktop. See the [current scoreboard](README.md#qwen4-35b-a3b-ud-q4_k_xl--radeon-8060s-desktop) for matched peer comparisons.

In the hipEngine-only comparisons leading up to this run, fixed-size Q8 projections raised public decode medians from 41.67 to 42.89 tok/s on English and from 41.64 to 42.91 tok/s on a mixed Japanese/English rerun. The initial mixed-language bracket was slower (41.69 to 41.34 tok/s); all six pairs in the rerun favored the new kernel. Greedy outputs matched. [Paired timings and matched GPU traces](results/2026-12-05-gfx1151-qwen4-q8-fixed-decode.json).

Sharing converted Q8 scales raised public 4K/128 prefill from 479.6–480.3 to 481.5–482.6 tok/s on two prompts. All six timed pairs favored the new kernel, with identical greedy output. [Paired timings and GPU traces](results/2026-12-05-gfx1151-qwen4-q8-shared-scale.json).

Single-wave Q5_K repair raised public 4K/128 prefill from 481.0–481.5 to 495.2–495.5 tok/s on two prompts (+2.84–3.00%). All six timed pairs improved with identical greedy output. [Paired timings and GPU traces](results/2026-12-05-gfx1151-qwen4-q5-wave32-repair.json).

Single-wave Q4_K repair raised public 4K/128 prefill from 496.0–496.8 to 500.2–500.3 tok/s (+0.68–0.87%) on two prompts, with identical greedy outputs in all six timed pairs. [Paired timings and GPU traces](results/2026-12-05-gfx1151-qwen4-q4-wave32-repair.json).

Alternating shared-memory buffers in Q5_K expert down raised public 4K/128 prefill from 498.2–499.7 to 499.6–501.0 tok/s (+0.25–0.27%) across two prompts, with identical greedy outputs. Five of six timed pairs improved. [Paired timings and GPU traces](results/2026-12-05-gfx1151-qwen4-q5-down-pingpong.json).

Specializing the Q6_K vocabulary projection raised public 4K/128 decode from 42.85–42.88 to 43.54–43.56 tok/s (+1.54–1.64%) on two prompts, with identical greedy outputs and prefill within 0.07%. [Paired timings and GPU traces](results/2026-12-05-gfx1151-qwen4-q6-head-fixed.json).

After the [Q4_K packing change](results/2026-12-04-gfx1151-qwen4-q4-token-pack.json), a separate hipEngine-only A/B measured **469.1–470.2 prefill tok/s** on two 4K prompts, up from 467.1–468.1 tok/s with identical greedy outputs. [Paired recurrent prefill timings](results/2026-12-05-gfx1151-qwen4-gdn-prescale.json).

The [two-column BF16 public API comparison](results/2026-12-05-gfx1151-qwen4-bf16-coltile.json) measured **478.8–479.9 prefill tok/s** on two 4K prompts, up from 474.0–474.7 after sharing BF16 projection inputs across two output columns. Greedy outputs matched. This run did not refresh the llama.cpp comparison.

| Prompt tokens | Decode before (tok/s) | Decode after (tok/s) |
| ---: | ---: | ---: |
| 512 | 39.23 | 43.14 |
| 777 | 36.93 | 43.58 |
| 1,840 | 29.06 | 42.68 |

Each row compares the two hipEngine attention paths on the same prompt and 128 decode transitions, with identical greedy outputs. [Short-context timings and GPU trace](results/2026-12-05-gfx1151-qwen4-qsa-dense-c1.json).

Reusing the device KV live count removed one synchronous upload per dense decode transition. In a separate public A/B, median decode rose from 46.63 to 46.77 tok/s at 512 prompt tokens and from 46.20 to 46.55 tok/s at 777. Greedy outputs matched. [Paired timings and copy counts](results/2026-12-05-gfx1151-qwen4-qsa-dense-live-count.json).

Aligned Q8 staging raised public 4K prefill from 500.92–501.43 to 503.47–503.52 tok/s across two prompts with identical greedy outputs. All six timed pairs improved, as did six additional Japanese pairs. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q8-aligned-codes.json).

Sharing one barrier for recurrent query and key normalization cut recurrent kernel time 2.18%. Removing the final per-token barrier cut it another 1.75% in a separate trace. Neither change produced a clear public 4K throughput gain. [Query/key timings](results/2026-12-05-gfx1151-qwen4-gdn-joint-norm.json) · [Final-barrier timings](results/2026-12-05-gfx1151-qwen4-gdn-rms-slot.json).

The exact 256-expert router raised public 4K prefill from 502.88–502.92 to 506.12–506.59 tok/s on two prompts with identical greedy outputs. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-router-fixed.json).

Exchanging gated-residual values within one wave raised public 4K prefill from 506.53–507.56 to 507.85–508.89 tok/s on two prompts. All six timed pairs improved with identical greedy outputs; decode medians differed by less than 0.04%. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-gr-wave-gate.json).

In a separate hipEngine A/B, unpacking aligned Q4_K gate/up weights four bytes at a time raised public 4K prefill from 527.84–529.01 to 532.73–534.06 tok/s on code and English prompts. All six timed pairs improved with identical greedy outputs. In the English trace, the 24 affected prefill dispatches fell from 615.98 to 546.49 ms; decode dispatches were unchanged. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q4-gate-word.json).

Loading the Q5_K fifth-bit plane once per weight block and unpacking weights by word raised public 4K prefill from 531.77–532.90 to 540.80–542.57 tok/s on code and English prompts. All six timed pairs improved with identical greedy outputs. The 16 affected prefill dispatches fell from 480.97 to 362.44 ms in the English GPU trace. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q5-gate-word.json).

Reusing those packed Q5_K words across adjacent subblocks then raised public 4K prefill from 540.42–541.28 to 542.49–543.45 tok/s on code and English prompts. All six prefill pairs improved and greedy outputs matched. The English trace put the 16 affected calls at 351.41 ms, down from 360.56 ms. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q5-gate-pair.json).

Reusing packed Q4_K gate/up words across adjacent subblocks raised median public 4K prefill by 0.08% on code and 0.20% on English. All six timed prefill pairs improved with identical greedy outputs. In the English GPU trace, the 24 affected calls fell from 543.62 to 536.72 ms, with no change in decode dispatches. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q4-gate-pair.json).

Specializing complete eight-row tiles and coalescing output stores for Q5_K expert down raised public 4K prefill from 543.77–544.31 to 546.64–547.24 tok/s on code and English prompts. All six timed prefill and full-request pairs improved with identical greedy outputs. The 16 affected calls fell from 460.62 to 420.67 ms in the English GPU trace, with unchanged decode compute dispatch counts. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q5-full-tile.json).

In an earlier hipEngine-only test, scalar row bases for Q8 activation loads raised public 4K prefill from 508.66–509.16 to 517.22–517.33 tok/s on code and Japanese prompts. All six timed pairs improved with identical greedy outputs. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q8-stage4-sbase.json).

Batching two Q8 activation load steps raised public 4K prefill from 517.78–518.39 to 518.53–519.01 tok/s in a separate A/B. All six timed prefill pairs improved with identical greedy outputs. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q8-stage4-pairact.json).

Using one exponential per finite-score softmax update cut the ten long sparse-attention dispatches from 329.22 to 308.14 ms in a public 4K prefill trace. In a separate paired run, code prefill rose from 525.78 to 527.52 tok/s, Japanese prefill was flat, and greedy outputs matched. [Timings and traces](results/2026-12-05-gfx1151-qwen4-qsa-single-exp.json).

Column-first scheduling cut the 40 fixed K512 Q8 dispatches from 126.08 to 125.74 ms in a public 4K prefill trace. Paired public throughput was effectively unchanged, and greedy outputs matched. [Timings and traces](results/2026-12-05-gfx1151-qwen4-q8-fixed-fma.json).

Pairing independent rows in the aligned Q8 projection raised public 4K prefill from 526.22–527.00 to 528.68–528.94 tok/s on two prompts. All six paired prefill times improved with identical greedy outputs. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q8-stage4-fma.json).

Specializing complete four-row tiles in Q6_K expert down raised public 4K prefill from 524.93–525.47 to 526.28–526.47 tok/s on English and mixed-language prompts. All six paired prefill times improved with identical greedy outputs. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-q6-full-tile.json).

Distributing gated-residual input loads across the wave cut the 80 affected 4K prefill dispatches from 895.55 to 886.01 ms. Public throughput was effectively unchanged in the paired runs, and greedy outputs matched. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-gr-wave-input.json).

Loading eight aligned BF16 weights at a time raised public 4K prefill from 515.94–519.19 to 522.32–524.30 tok/s on code and Japanese prompts. All six timed prefill pairs improved with identical greedy outputs. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-bf16-vec.json).

On 512–768-token prompts with 128 decode transitions, two-head dense attention cut prefill median latency by 0.16–0.71% across three prompts with identical greedy outputs. The 4K request keeps the existing route. [Paired timings and traces](results/2026-12-05-gfx1151-qwen4-qsa-dense-head-pair.json).

## Qwen3.8-27B speculative diagnostics — ZBook

A matched public streaming run on **zbook / Radeon 8060S** (`gfx1151`),
`Q4_K_M`, production profile and BF16 KV uses all ten mtpbench prompts plus
eight category heldouts, two repetitions and 256 greedy outputs per request.
One request runs at a time with rotating method order and no prefix cache;
three target owners remain resident, with AR/MTP sharing one.

| Method | Pooled request tok/s | Pooled arrival transitions/s | Median first token (s) |
| --- | ---: | ---: | ---: |
| AR | 9.01 | 9.13 | 0.460 |
| MTP budget 3 | 15.05 | 15.47 | 0.539 |
| EAGLE-4 depth 3 | 14.45 | 14.98 | 0.690 |
| DSpine budget 5 | 11.24 | 11.59 | 0.774 |

Request rate divides total output tokens by external request wall time;
arrival rate divides total output transitions by first-to-last token arrival
time. Every method repeats exactly and runs its intended route. All three
speculative methods produce identical IDs, but differ from production AR on
13 of 18 prompts. These are diagnostic timings, not an AR-equivalent quality
claim or a desktop result. MTP's request rate exceeds EAGLE-4 by 4.10% in this
session; all methods slow in the second repetition. First-use latency is
recorded separately and is not a process-cold measurement.
[Commands, IDs, stream arrivals, manifests and per-category results](results/2026-11-12-qwen38-public-production-comparison.json).

The short `Q4_K_M` EAGLE-4 depth sweep on **zbook / Radeon 8060S**
(`gfx1151`, ten mtpbench prompts, 25 outputs, three repetitions) does not
establish a winning depth. Reconstructing throughput from the saved per-prompt
median times gives **17.94 tok/s at depth 2** and **17.87 tok/s at depth 3**;
the previously reported depth-3 figure, 18.61 tok/s, is a median of prompt rates.
Q8 drafter timing gains survive reaggregation within each method, but these
harness-only measurements do not establish public serving performance or an
EAGLE-versus-MTP ranking. The MTP suite also uses a different token denominator.
[Reproducible correction, commands, source hashes, and evidence limitations](results/2026-11-12-qwen38-specdec-reaggregation.json).

A fixed-prefix verifier diagnostic on the same host, using the public production
owner, measures increasing cost from two through eight rows. At a 64-token
prefix, four/six/eight rows take 122.14/149.37/167.83 ms; at 2048 tokens they take
144.13/177.25/213.28 ms (unprofiled medians, six repetitions). All measured IDs
match the greedy teacher and public AR. Kernel tracing attributes the short-prefix
cost mainly to quantized projections; longer-prefix attention also grows per row.
These are verifier-only timings, not end-to-end method rankings.
[Protocol, selected variants, samples and kernel attribution](results/2026-11-12-qwen38-verifier-width/summary.json).

## Hy4 Flash optimization history

These experiments used Hy4 Flash Q4_K_M on `zbook`. See the
[scoreboard](README.md) for the current cross-engine comparison.

Single-request runs on the Radeon 8060S (`gfx1151`) use SSD-backed Engram,
FP32 latent KV and no speculation. Earlier gains came from
[grouping projections](results/2026-11-21-gfx1151-hy4-selected-f32-diagnostic.json),
[chunking prefill](results/2026-11-21-gfx1151-hy4-chunk-prefill-diagnostic.json),
[tiling dense Q8_0](results/2026-11-21-gfx1151-hy4-dense-q8-diagnostic.json), and
[tiling selected head and expert projections](results/2026-11-21-gfx1151-hy4-selected-pack8-diagnostic.json).

A wave-per-column Q4_K expert kernel raised prefill from **6.67–6.73 to
12.20–12.51 tok/s** and decode from **3.88–3.99 to 5.84–5.86 tok/s** at
65 and 129 input tokens. All four paired cases matched full logits and greedy
IDs. [Paired results and default-route trace](results/2026-11-21-gfx1151-hy4-q4-wavecol-diagnostic.json).

A [BLAS router diagnostic](results/2026-11-21-gfx1151-hy4-router-blas-diagnostic.json)
raised prefill by 6.25% at 257 input tokens. It did not become the default:
the [numerical check](results/2026-11-21-gfx1151-hy4-router-blas-numerics.json)
found a long-context KL divergence of 0.146, above the 0.05 limit.

In the [four-token head projection replay](results/2026-11-22-gfx1151-hy4-head-fourrows-screen.json),
four-token tiles ran 7.88% faster than two-token tiles, including transfers,
across 36 key and value projections from two 545-token prompts. Every output
matched bit for bit. In [public generation](results/2026-11-22-gfx1151-hy4-head-fourrows-ab.json),
the four-token path won all four prefill and request timings at 545 input
tokens, lowering request latency by 0.47%. Results at 65 input tokens were
mixed. In a [fresh process](results/2026-11-22-gfx1151-hy4-head-fourrows-repeat.json),
all four 545-token pairs again improved, with request latency 0.59% lower.
The short code prompt regression did not repeat. All 32 requests across the
two runs matched full logits and greedy tokens. The [registered default](results/2026-11-22-gfx1151-hy4-head-fourrows-production.json)
raised prefill throughput by 0.54% and lowered request latency by 0.44%
across both depths. It matched all 16 requests bit for bit and retained the
paired kernel for singleton decode and incomplete tiles. In the [512-token
same-file rerun](results/2026-11-22-gfx1151-hy4-head-fourrows-same-file-p512.json),
pinned ROCm llama.cpp still led by 12.23× in prefill and 1.67× in decode.
All 24 greedy continuations matched; full logits were not compared across engines.
A [separate transfer profile](results/2026-11-22-gfx1151-hy4-copy-roles.json)
attributed 18.17 GiB of requested prefill copies to projection stages. Expert
gate/up, attention value and key projections, and the routed expert tail
accounted for 69.34% of those bytes. Device copy events occupied 0.65 s of
the trace; neither byte volume nor blocking copy-call time estimates the
latency saved by removing copies. A [value-to-output projection replay](results/2026-11-22-gfx1151-hy4-attn-output-resident-screen.json)
kept projected values on the GPU through gate multiplication and removed one
readback per chain. Stage throughput rose 6.41% over 24 bitwise-identical
prefill operand sets. Only the control fed generation in that replay. A
[public comparison](results/2026-11-22-gfx1151-hy4-attn-output-resident-ab.json)
raised prefill throughput by 2.92% and reduced end-to-end latency by 1.79%
at 65 and 545 input tokens. The candidate won all eight pairs on both
measures and matched full logits and greedy tokens in all 16 requests. The
[default route](results/2026-11-23-gfx1151-hy4-attn-output-resident-production.json)
reproduced the gain against the host fallback: 2.96% higher prefill
throughput and 1.75% lower request latency, with all 16 requests exact.
At 545 input tokens it removed 714 readbacks (1,224 MiB of requested copy
bytes) per request. Decode dispatch did not change. In a [separate 512-token
rerun](results/2026-11-23-gfx1151-hy4-resident-output-same-file-p512.json),
ROCm llama.cpp led by 12.38× in prefill and 1.66× in decode, with all 24
greedy continuations matching. HipEngine's rates were 1.50% lower for prefill
and 0.65% lower for decode than in the previous 512-token session. This is
not a paired comparison of the runtime change. A [512-token copy profile](results/2026-11-23-gfx1151-hy4-resident-output-profile.json)
confirmed 672 fewer prefill readbacks and 1,152 MiB less requested copy
payload, with no change in decode copies. Paired Q4_K experts took 7.21 s
of GPU kernel time; host attention took 4.91 s in a separate run.
A [query-projection replay](results/2026-11-23-gfx1151-hy4-resident-query-screen.json)
passed the intermediate projection directly to the next GPU kernel. The
chain used two copies instead of four and raised stage throughput by 16.37%
across 24 bitwise-identical operand sets from two 545-token prompts. Only
host-path outputs fed generation in that run. In the [public comparison](results/2026-11-23-gfx1151-hy4-resident-query-ab.json),
all 16 requests matched full logits and greedy tokens. The query stage
ran at 1.172× the host-staged rate, but request latency improved in only
four of eight pairs. Both repetitions of the 65-token English explanation
prompt were slower overall. In a [fresh-process repeat](results/2026-11-23-gfx1151-hy4-resident-query-repeat.json),
the candidate was slower in three of four 65-token pairs and faster in
three of four 545-token pairs. Across both sessions, the respective totals
were six losses and six wins out of eight pairs at each depth. All 32
requests matched full logits and greedy tokens. The short-prompt regression
keeps the host-staged query path as the default.

A [paired Q4_K expert replay](results/2026-11-23-gfx1151-hy4-paired-routebranch-screen.json)
moved the partner check outside the accumulation loop. Including staging
and readback, throughput increased by 26.15% for gate/up and 23.87% for down.
All 36 outputs matched bit for bit. The trace showed 96 vector registers per
thread instead of 64, with no scratch allocation in either path. Only the
shipping path fed generation in the replay. The [public comparison](results/2026-11-23-gfx1151-hy4-paired-routebranch-ab.json)
showed 6.09% higher prefill throughput and 3.79% lower request latency.
All eight pairs improved on both measures, and all 16 requests matched
full logits and greedy tokens. The [registered default](results/2026-11-23-gfx1151-hy4-paired-routebranch-production.json)
reproduced the gain against the pre-change binary: 6.15% higher prefill
throughput and 3.85% lower request latency across 65 and 545 input tokens.
All eight pairs improved on both measures and all 16 requests matched.
The default-route trace confirmed 492 specialized launches with no scratch
allocation. Decode dispatch was unchanged. In a [matched 512-token rerun](results/2026-11-23-gfx1151-hy4-paired-routebranch-same-file-p512.json),
hipEngine measured 21.37–21.44 prefill tok/s and 6.65–6.66 decode tok/s.
Pinned ROCm llama.cpp still led by 11.57× in prefill and 1.66× in decode.
All 24 greedy continuations matched; cross-engine full logits were not compared.
HipEngine's rates rose 7.29% and 0.55% from the previous session; that
comparison does not isolate the kernel change. A [follow-up profile](results/2026-11-23-gfx1151-hy4-paired-routebranch-profile.json)
recorded 6.23 s of paired Q4_K kernel time versus 7.21 s in the previous
trace, with the same launch count, copy volume, and decode dispatch counts.
A [dense projection trace](results/2026-11-23-gfx1151-hy4-dense-role-trace.json)
reconciled all 6,944 dense Q8_0 launches at 512 tokens. Attention output and
gate took 1.26 s and 1.08 s, together 65.4% of the 3.57 s kernel-time sum.
A [column-tile replay](results/2026-11-23-gfx1151-hy4-dense-cols16-screen.json)
found that processing 16 instead of eight columns increased throughput by
10.64% on the 3,072-to-8,192 gate projection but slowed attention output.
All 32 outputs matched. In a [gate-only public comparison](results/2026-11-23-gfx1151-hy4-dense-cols16-gate-ab.json),
the wider tile left request latency flat at 65 and 545 input tokens and
won four of eight pairs. All 16 requests matched full logits and greedy
tokens. Production keeps eight-column tiles. [Compile-time input widths](results/2026-11-23-gfx1151-hy4-dense-fixed-width-screen.json)
reduced attention output replay throughput by 4.93% across widths 8,192 and
16,384. All 16 outputs matched bit for bit; the runtime width remains the default.
An [aligned scale-load replay](results/2026-11-23-gfx1151-hy4-dense-aligned-scale-screen.json)
matched the same outputs but reduced throughput by 0.99% overall. An
[eight-row tile](results/2026-11-23-gfx1151-hy4-dense-rows8-screen.json)
increased attention output replay throughput by 32.98% versus four rows,
with all 16 outputs bit-identical. In a [public generation comparison](results/2026-11-23-gfx1151-hy4-dense-rows8-ab.json)
at 65 and 545 input tokens, the eight-row tile raised prefill throughput by
2.47% and lowered request latency by 1.52%. All 16 requests matched full
logits and greedy tokens.
Host attention took 4.53 s in a separate run. A [matched host breakdown](results/2026-11-23-gfx1151-hy4-attention-stages.json)
attributed 2.57 s to score multiplication and scaling and 1.47 s to value
multiplication, together 88.8% of attributed host attention time. A
[feature-major key replay](results/2026-11-23-gfx1151-hy4-feature-major-keys-screen.json)
reduced throughput by 23.0% versus row-major keys across 24 chunks, including
the cost of writing new keys. The default cache layout is unchanged. On the
same chunks, [forcing the Haswell OpenBLAS kernel](results/2026-11-23-gfx1151-hy4-openblas-core-screen.json)
reduced throughput by 22.3% versus the automatically selected SkylakeX kernel.
A [block-unroll replay](results/2026-11-23-gfx1151-hy4-routebranch-unroll-screen.json)
found that one- and six-block unrolling slowed both projection roles, even
though all 36 outputs matched. The two-block loop remains the default.
Using a [compile-time activation stride](results/2026-11-23-gfx1151-hy4-routebranch-stride-screen.json)
in that loop sped up down projections by 1.75% but slowed gate/up by 1.21%
in the replay. All 36 outputs matched bit for bit. Applied only to down
projections in [public generation](results/2026-11-23-gfx1151-hy4-fixedstride-down-ab.json),
the fixed stride left aggregate request latency flat and won only three of
eight pairs. All 16 requests matched full logits and greedy tokens. The runtime
stride remains the default.

Sharing transfers between the expert gate and up projections improved the four
65- and 129-token cases by 2.7% in prefill and 3.3% in decode (geometric means
of paired throughput ratios). All full-logit hashes and greedy IDs matched.
[Paired transfer timings and default-route check](results/2026-11-21-gfx1151-hy4-selected-pair-diagnostic.json).

Keeping the expert down projection, weighted sum, and routed up projection on
the GPU sped up that stage by **1.28× at one token** and **1.11× at 32 tokens**
(geometric means across six real-operand comparisons per width). Across four
65- and 129-token requests, end-to-end prefill and decode changed by +0.60%
and +0.47%, with mixed per-case results. All full-logit hashes matched.
[Stage and request timings](results/2026-11-21-gfx1151-hy4-routed-tail-diagnostic.json).

Staging one input for the attention Q-A, KV-A, and gate projections, and
for the feed-forward gate and up projections, improved decode by **3.2%**
across four 65- and 129-token cases. Prefill changed by +0.4%, with mixed
per-case results. Both figures are geometric means of paired throughput
ratios. All full-logit hashes and greedy IDs matched.
[Shared dense projection timings](results/2026-11-21-gfx1151-hy4-dense-group-diagnostic.json).
A [three-projection feed-forward comparison](results/2026-11-21-gfx1151-hy4-ffn-input-group-diagnostic.json)
raised prefill throughput by 4.56% at 513 prompt tokens but reduced it by
0.99% at 129 tokens, with identical logits in all 16 requests. On
[Japanese and mixed-language prompts](results/2026-11-21-gfx1151-hy4-ffn-input-group-heldout.json),
prefill throughput rose 4.30% at 577 tokens and changed by +0.37% and
−0.53% at 129 and 321 tokens. All 24 follow-up requests matched logits
and greedy tokens. A [projection-stage screen](results/2026-11-21-gfx1151-hy4-ffn-input-group-stage.json)
measured 1.22× throughput at one token and 1.11× at 32 tokens, with one
fewer upload and one fewer readback per group. The [production-route
comparison](results/2026-11-21-gfx1151-hy4-ffn-input-production-ab.json)
matched all 16 outputs and full-logit hashes but reduced 65-token prefill
throughput by 3.43%. A [decode-only comparison](results/2026-11-21-gfx1151-hy4-ffn-input-decode-ab.json)
raised decode throughput by 1.13% at 65 and 545 input tokens, with
identical prefill and decode logits in all 16 requests. The [production
path](results/2026-11-21-gfx1151-hy4-ffn-input-decode-production.json)
now groups these projections only during decode. It improved decode
throughput by 0.75% across the same four cases, with identical logits
and greedy tokens.

Pairing prompt routes to the same expert improved prefill by **14.6%**
across four 65- and 129-token cases, from 11.86–14.13 to 14.02–15.82 tok/s.
All full-logit hashes and greedy IDs matched. Decode uses the same kernel
in both arms; its timing differences do not measure a decode optimization.
[Paired expert projection timings](results/2026-11-21-gfx1151-hy4-expert-pairrows-diagnostic.json).
A [workgroup-size comparison](results/2026-11-22-gfx1151-hy4-expert-workgroup.json)
matched all 36 projection outputs bit for bit. Compared with 128 threads,
64 threads raised gate/up throughput by 0.35% but lowered down-projection
throughput by 0.42%, including transfers. The 256-thread version slowed
both projections. Production keeps 128 threads. A [grid-order comparison](results/2026-11-22-gfx1151-hy4-expert-grid.json)
matched all 36 projection outputs but slowed gate/up by 2.09–2.85% and
the down projection by 1.41–3.32%, including transfers. Production keeps
its existing launch order. An [aligned Q4_K header comparison](results/2026-11-22-gfx1151-hy4-expert-header-screen.json)
raised staged gate/up throughput by 7.06% and down throughput by 6.23%,
with bit-identical outputs for all 36 operand sets. The [request comparison](results/2026-11-22-gfx1151-hy4-expert-header-ab.json)
raised prefill throughput by 3.08% at 65 tokens and 5.54% at 545 tokens,
with exact logits and greedy tokens in all 16 requests. Production dispatch
was unchanged in this comparison. The [integrated kernel](results/2026-11-22-gfx1151-hy4-expert-header-production.json)
raised prefill throughput by 2.09% at 65 tokens and 5.03% at 545 tokens.
All 16 requests matched and a default request trace confirmed aligned loads.
In the separate [single-route decode replay](results/2026-11-22-gfx1151-hy4-decode-header-screen.json),
aligned header loads matched all 36 projection outputs. Across projection
roles, kernel throughput rose 5.17–5.31% and throughput including readback
rose 0.59–3.06% without tracing. The [public decode comparison](results/2026-11-22-gfx1151-hy4-decode-header-ab.json)
raised decode throughput by 0.43%, winning seven of eight pairs at 65 and
545 input tokens. Total latency fell 0.09%. All 16 requests matched full logits
and greedy tokens. The [integrated decode path](results/2026-11-22-gfx1151-hy4-decode-header-production.json)
raised decode throughput by 0.78% and reduced request latency by 0.57% over
the same four cases, with exact outputs. A default request trace confirmed
aligned loads during decode and byte loads in the singleton prompt tail.
A [scalar-header decode replay](results/2026-11-22-gfx1151-hy4-decode-uniform-screen.json)
matched all 36 projection outputs. Relative to aligned vector loads, kernel
throughput rose 30.69–30.87% across roles; throughput including launch and
readback rose 14.54–16.55% without tracing. In the [public decode comparison](results/2026-11-22-gfx1151-hy4-decode-uniform-ab.json),
scalar headers raised decode throughput by 1.63% at 65 and 545 input tokens,
winning all eight decode pairs. All 16 requests matched logits and greedy
tokens. Overall request latency fell 0.55%. With [scalar headers selected by default](results/2026-11-22-gfx1151-hy4-decode-uniform-production.json),
decode throughput rose 2.03% over aligned vector loads and request latency
fell 0.71%. The scalar path won all eight decode pairs and seven of eight
request pairs, with exact logits and greedy tokens in all 16 runs. The default
trace confirmed scalar loads during decode and byte loads in the singleton
prompt tail. A [fixed-width decode replay](results/2026-11-22-gfx1151-hy4-decode-fixed-screen.json)
matched all 36 outputs for both unroll factors. Fully unrolling six blocks
raised kernel throughput by 9.73–9.87% across roles and throughput including
launch and readback by 2.96–5.54% without tracing. It used 96 vector registers
versus 48 for the dynamic loop, with no scratch in either arm. Only the
registered dynamic loop fed generation in the replay. In the [public request comparison](results/2026-11-22-gfx1151-hy4-decode-fixed-ab.json),
full unrolling raised decode throughput by 0.68%, winning all eight timing
pairs. Total request latency fell 0.09% overall, with mixed results by prompt
length. All 16 requests matched full logits and greedy tokens. The
[registered unrolled kernel](results/2026-11-22-gfx1151-hy4-decode-fixed-production.json)
raised decode throughput by 0.77% and lowered end-to-end latency by 0.29%,
winning all eight pairs on both measures. All 16 requests matched exactly,
and a default trace confirmed the paired and singleton prefill paths were
unchanged. In the [512-token same-file rerun](results/2026-11-22-gfx1151-hy4-scalar-decode-same-file-p512.json),
hipEngine decode throughput rose 1.16% and prefill fell 1.19% compared with the
[previous session](results/2026-11-22-gfx1151-hy4-uniform-header-same-file-p512.json).
Those session-to-session differences do not isolate the decode change. A
[refreshed profile](results/2026-11-22-gfx1151-hy4-post-scalar-decode-profile.json)
recorded 7.57 s in paired Q4_K experts and 3.42 s in dense Q8_0 during prefill.
Host attention took 5.13 s in a separate run. Both profiles matched the saved
nine-token continuation. A [paired reduction replay](results/2026-11-22-gfx1151-hy4-paired-dpp-screen.json)
replaced shuffles with lane shifts and preserved all 36 outputs. Throughput
including staging and readback rose 2.93% for gate/up and 2.76% for down.
Only the original kernel fed generation in the replay. The [public request comparison](results/2026-11-22-gfx1151-hy4-paired-dpp-ab.json)
raised prefill throughput by 2.11% and lowered total latency by 1.94% at 321
and 577 input tokens. It won all eight pairs on both measures. All 16 runs
matched the saved full logits and greedy tokens. The [registered specialization](results/2026-11-22-gfx1151-hy4-paired-dpp-production.json)
raised prefill throughput by 2.18% and lowered request latency by 2.01% over
the scalar-header shuffle path. All eight pairs improved on both measures,
and all 16 requests matched exactly. A default request trace confirmed
lane shifts only in paired prefill, with unchanged singleton and decode paths.
A [header-base replay](results/2026-11-22-gfx1151-hy4-paired-header-base-screen.json)
computed the shared address before the block loop, cutting compiled lane-read
instructions from four to two. Including staging and readback, throughput
rose 1.04% for gate/up and 0.76% for down. All 36 projection outputs matched;
the replay did not measure request throughput. In the [public comparison](results/2026-11-22-gfx1151-hy4-paired-header-base-ab.json),
prefill throughput rose 0.55% and request latency fell 0.50% at 321 and 577
input tokens. The candidate won seven of eight prefill pairs and six of eight
latency pairs; all 16 requests matched full logits and greedy tokens. The
[registered path](results/2026-11-22-gfx1151-hy4-paired-header-base-production.json)
raised prefill throughput by 0.17% and lowered latency by 0.16% overall.
Both measures improved in seven of eight pairs. At 577 tokens, prefill
throughput rose 0.38%; at 321 tokens it was effectively flat (−0.04%).
All 16 requests matched exactly, and the default trace confirmed unchanged
singleton prefill and decode dispatch. In the [512-token same-file rerun](results/2026-11-22-gfx1151-hy4-paired-prefill-same-file-p512.json),
hipEngine prefill throughput rose 1.67% and decode throughput rose 0.41%
compared with the previous session. ROCm llama.cpp still had 12.42× the prefill
throughput and 1.69× the decode throughput. All 24 greedy continuations
matched; these session-to-session differences do not isolate either change.
A [shared activation replay](results/2026-11-22-gfx1151-hy4-paired-activation-lds-screen.json)
matched all 36 outputs but lost every timing comparison. Including staging
and readback, throughput fell 31.17% for gate/up and 29.67% for down. The
candidate used 12 KiB of workgroup shared memory and 128 vector registers,
versus no shared memory and 64 vector registers for the direct-load kernel.

A [row-indexing screen](results/2026-11-22-gfx1151-hy4-expert-row-shift-screen.json)
replaced division with a shift, improving staged throughput by 1.44% for
gate/up and 0.35% for down with identical outputs. In [public generation](results/2026-11-22-gfx1151-hy4-expert-row-shift-ab.json),
prefill throughput rose 0.67% and request latency fell 0.27% across four cases.
All 16 requests matched logits and greedy tokens, but results at 545 tokens
varied with run order. On [held-out requests](results/2026-11-22-gfx1151-hy4-expert-row-shift-heldout.json),
shift-based indexing raised prefill throughput by 0.33% across four cases and
won all eight 577-token pairs in both run orders. All 32 requests matched
saved logits and greedy tokens. The [production comparison](results/2026-11-22-gfx1151-hy4-expert-row-shift-production.json)
raised prefill throughput by 0.92% and lowered request latency by 0.53% at 65
and 545 input tokens. All 16 requests matched exactly, and the default trace
confirmed the shift for aligned, power-of-two fanout. Other shapes use division.
In a [fixed-width loop replay](results/2026-11-22-gfx1151-hy4-expert-unroll-screen.json),
unrolling two Q4_K blocks at a time raised staged throughput by 2.31% for
gate/up and 1.99% for down. Full unrolling slowed both projections. All
36 operand sets matched the registered kernel bit for bit. In [public generation](results/2026-11-22-gfx1151-hy4-expert-unroll-ab.json),
the two-block candidate raised prefill throughput by 1.60% and reduced
request latency by 1.49% at 321 and 577 input tokens. It won all 16 timing
pairs for both measures, with identical logits and greedy tokens in all 32
requests. The [registered specialization](results/2026-11-22-gfx1151-hy4-expert-unroll-production.json)
raised prefill throughput by 1.68% and reduced request latency by 1.60% on
the same workloads, with exact logits and greedy tokens in all 32 requests.
A [checked 32-bit offset replay](results/2026-11-22-gfx1151-hy4-expert-offset32-screen.json)
matched all 36 outputs. Staged down throughput rose 0.88% without tracing and
1.18% with tracing. Gate/up was flat without tracing and 1.64% faster with it.
The [down-only request comparison](results/2026-11-22-gfx1151-hy4-expert-offset32-down-ab.json)
measured 0.15% higher prefill throughput and 0.11% lower latency, with exact
logits and greedy tokens in all 16 requests. The Japanese prompt improved only
when the candidate ran second, so production keeps the current offsets.
A [wave-uniform header replay](results/2026-11-22-gfx1151-hy4-expert-uniform-header-screen.json)
replaced vector header loads with scalar loads and matched all 36 outputs.
Staged throughput rose 8.68% for gate/up and 7.42% for down without tracing.
In [public generation](results/2026-11-22-gfx1151-hy4-expert-uniform-header-ab.json),
prefill throughput rose 5.64% and request latency fell 5.07% at 321 and 577
input tokens. All eight timing pairs improved, and all 16 requests matched
full logits and greedy tokens. The [registered path](results/2026-11-22-gfx1151-hy4-expert-uniform-header-production.json)
raised prefill throughput by 5.71% and lowered request latency by 5.13% on
the same cases, with exact outputs. The default trace confirmed the scalar
loads for aligned six-block paired projections.
A [host route-map comparison](results/2026-11-22-gfx1151-hy4-expert-pair-map-screen.json)
matched all 18 maps and saved a median 4.60 μs per map. In [public generation](results/2026-11-22-gfx1151-hy4-expert-pair-map-ab.json),
the scan built maps at 1.46× the original rate, but prefill throughput fell
0.30% and request latency rose 0.19%. All 16 requests matched map digests,
logits, and greedy tokens. Production keeps the original builder.
A [single gate/up launch](results/2026-11-22-gfx1151-hy4-dual-pairrows.json)
removed 82–697 launches per prompt and preserved logits, but the registered
candidate reduced prefill throughput by 0.22% and increased request latency
by 0.30%. Production continues to launch the projections separately.
[Reusing expert route uploads](results/2026-11-21-gfx1151-hy4-expert-route-reuse-screen.json)
saved one upload per routed expert chain and preserved bitwise outputs.
The chain ran 5.20% faster at one token and 0.57% faster at 32 tokens;
a [public decode comparison](results/2026-11-21-gfx1151-hy4-expert-route-reuse-ab.json)
measured 0.55% higher decode throughput at 65 and 545 input tokens, with
identical logits and greedy tokens in all 16 requests. The [production
route](results/2026-11-21-gfx1151-hy4-expert-route-reuse-production.json)
reproduced the 0.55% decode gain and saved 1,312 uploads per 32 decode
transitions. A [prefill comparison](results/2026-11-22-gfx1151-hy4-prefill-route-reuse-ab.json)
removed 82 uploads at 65 tokens and 697 at 545 tokens, but reduced prefill
throughput by 0.18% across four cases. All 16 requests matched logits and
greedy tokens. Prefill still stages the gate/up and down routes separately.
[Batching expert selection](results/2026-11-21-gfx1151-hy4-expert-selection-diagnostic.json)
improved 65-token prefill throughput by 1.76% but reduced it by 0.41% at
545 tokens. All 16 requests matched logits and greedy IDs. A subsequent
[partial-selection replay](results/2026-11-22-gfx1151-hy4-partial-router-screen.json)
ran 6.30× as fast as scalar full sorting and 4.20× as fast as batched full
sorting. Expert order and routing weights matched in all 18 batches. In
[public generation](results/2026-11-22-gfx1151-hy4-partial-router-ab.json),
partial selection raised prefill throughput by 1.04% and reduced request
latency by 0.98% at 321 and 577 tokens, winning all eight pairs. Routes, logits,
and greedy tokens matched in all 16 requests. The [production selector](results/2026-11-22-gfx1151-hy4-partial-router-production.json)
raised prefill throughput by 1.21% and reduced latency by 1.14%, with exact
outputs in all 16 requests. It uses partial selection for multi-token FP32
chunks and the scalar selector for singleton prompt tails and decode.

[Reusing CPU activation buffers](results/2026-11-21-gfx1151-hy4-expert-activation-ab.json)
improved prefill throughput by **10.19%** across four 65- and 545-token
cases and reduced request latency by **6.04%** (geometric means). All 16
requests matched the previous production logits and greedy tokens. The
candidate used 9.75 MiB of host scratch per request at width 32 and did not
change decode. The [activation-only screen](results/2026-11-21-gfx1151-hy4-expert-activation-screen.json)
matched activation bits on all 18 operand sets. A [parallel activation
screen](results/2026-11-21-gfx1151-hy4-threaded-activation-screen.json)
measured 1.70× serial activation throughput with four CPU workers, including
submission and joining. All 18 outputs matched bit for bit. In the [public
comparison](results/2026-11-22-gfx1151-hy4-threaded-activation-ab.json), four
workers ran the activation at 2.28× serial throughput but reduced prefill
throughput by 1.07% across four 65- and 545-token cases. All 16 requests
matched logits and greedy tokens. The default stays serial. A [serial tile
screen](results/2026-11-22-gfx1151-hy4-tiled-activation-screen.json) cut
reusable scratch from 9.75 to 3.28 MiB with bit-identical outputs, but the
fastest tile ran at 0.996× the current activation throughput. A [native CPU
screen](results/2026-11-22-gfx1151-hy4-native-activation-screen.json) kept
NumPy's exponential and fused the surrounding operations. The activation ran
**5.84× faster** on 18 captured operand sets with bit-identical results. This
is operator throughput, not an end-to-end speedup. In [public generation](results/2026-11-22-gfx1151-hy4-native-activation-ab.json),
activation ran 5.66× as fast and all 16 requests matched baseline logits and
greedy tokens. Prefill throughput fell 0.42% and request latency rose 0.52%.
Production keeps the NumPy path. In a [paired prefill profile](results/2026-11-22-gfx1151-hy4-native-activation-profile.json),
native activation saved 2.41 s on each 545-token case, but prefill took
0.71–0.79 s longer. Host attention added 0.88–0.89 s, the largest measured
increase. A [follow-up on the 545-token code prompt](results/2026-11-22-gfx1151-hy4-native-activation-clock.json)
found that 98.2–99.5% of the extra attention time was spent on the calling
thread. CPU clock samples were lower in the native arm; these snapshots do
not establish why attention slowed. Restricting the production inference
thread to [four cores sharing L3](results/2026-11-22-gfx1151-hy4-caller-affinity.json)
matched all 16 requests and changed prefill throughput by +0.35% overall,
with opposite results on the two 65-token cases. Production leaves CPU
scheduling unrestricted.
An [integer-dot gate/up screen](results/2026-11-21-gfx1151-hy4-expert-dp4a-diagnostic.json)
lost all 18 stage comparisons at both tested workgroup sizes. The faster
integer variant achieved 0.786× the paired FP32 throughput with staging and
activation included. A separate [compact tiled gate/up screen](results/2026-11-21-gfx1151-hy4-expert-tiled-mmq-diagnostic.json)
was 1.17× faster than paired FP32 across all 18 samples, with up to 2.03%
relative L2 error after activation. In a [public generation comparison](results/2026-11-21-gfx1151-hy4-expert-tiled-ab-diagnostic.json),
compact gate/up raised prefill throughput by 14.79% across four 129- and
513-token cases, but changed the greedy continuation on one case. In a
[teacher-forced check](results/2026-11-21-gfx1151-hy4-expert-tiled-numerics.json),
its maximum KL divergence was 0.574 nats against a 0.05 limit. The FP32
default is unchanged.

Threading only the multi-token FP32 router improved prefill throughput by
**2.43%** and reduced whole-request latency by **1.57%** across four 129- and
513-token cases (geometric means). Decode stayed on the serial path and
measured 0.07% slower. All 16 requests matched full-logit hashes and greedy IDs.
[Paired router timings and default-route check](results/2026-11-21-gfx1151-hy4-threaded-router-diagnostic.json).
[Overlapping the host router with the GPU routed-input projection](results/2026-11-22-gfx1151-hy4-router-overlap-ab.json)
reduced prefill throughput by 0.73% across four 65- and 545-token cases,
with identical logits and greedy tokens in all 16 requests. The production
schedule is unchanged.

Reusing Q8_0 attention-head weights across two prompt tokens improved
prefill throughput by **1.81%** and reduced whole-request latency by **1.15%**
across four 129- and 513-token cases (geometric means). Decode used the same
kernel and measured 0.58% slower. All 16 requests matched full-logit hashes
and greedy IDs. [Projection and request timings](results/2026-11-21-gfx1151-hy4-head-pairrows-diagnostic.json).

The same Q8_0 kernel now derives head indices for single-token prompt tails
and decode, avoiding **84 index uploads per decode step**. In the first
65- and 545-token comparison, decode won seven of eight pairs but aggregate
throughput fell 0.29%. A separate six-repeat comparison at 65 tokens won all
12 decode pairs, raising throughput by **1.33%** and reducing whole-request
latency by 0.77%. All 40 timed requests matched the prior prefill and decode
logits and greedy tokens. [Both comparisons and the default-route trace](results/2026-11-22-gfx1151-hy4-singleton-heads.json).

In a [rotary coefficient reuse comparison](results/2026-11-22-gfx1151-hy4-rope-ab.json),
request-local tables preserved all logits and greedy tokens across 16 requests.
Throughput was essentially unchanged (+0.03% prefill, +0.07% decode), and
whole-request latency rose 0.09%. The default still computes coefficients
on demand.

Host attention still uses strided latent values. [Packing them once per
chunk](results/2026-11-22-gfx1151-hy4-packed-latent-screen.json) preserved
all 24 outputs bit for bit but achieved only 0.962× the strided throughput
including the copy. A [persistent contiguous value plane](results/2026-11-22-gfx1151-hy4-persistent-latent-screen.json)
also matched all 24 outputs but ran at 0.956× the strided throughput when
it included the incremental row writes. [Reusing score
buffers](results/2026-11-21-gfx1151-hy4-host-mla-diagnostic.json) did not improve
request throughput at 129 and 257 tokens. [Batching score
multiplies](results/2026-11-21-gfx1151-hy4-bulk-scores-diagnostic.json) did not
improve prefill at 129 or 513 tokens. Both matched full logits in their
request benchmarks. A [parallel host attention screen](results/2026-11-21-gfx1151-hy4-threaded-mla-screen.json)
matched serial outputs bit for bit. Four workers sped up attention at
prompt offsets 224 and 480, but slowed it at offset zero. With BLAS
limited to one thread, a [public request comparison](results/2026-11-21-gfx1151-hy4-threaded-mla-ab-diagnostic.json)
measured **2.31% higher prefill throughput** and **2.21% lower request
latency** across four 289- and 545-token cases. Full-logit hashes and
outputs matched in all 24 requests, including the 97-token controls that
stayed serial. The default is unchanged: with [uncapped BLAS on real
operands](results/2026-11-21-gfx1151-hy4-threaded-mla-blas.json), four workers
ran at 0.74× serial attention throughput at prompt offset 480.
A [wrapped-window replay](results/2026-11-22-gfx1151-hy4-wrapped-mla-screen.json)
ran host attention at 2.58× serial throughput with four workers and
single-threaded BLAS, including ring copies and thread synchronization.
All 12 chunks matched attention outputs and final cache state bit for bit.
Only serial output fed the replay. In [public generation](results/2026-11-22-gfx1151-hy4-wrapped-mla-ab.json),
four workers sped up the wrapped stage by 2.10× at 577 input tokens, but
prefill and total request time were essentially unchanged. All 16 requests
matched saved logits and greedy tokens. A [combined comparison](results/2026-11-22-gfx1151-hy4-combined-mla-ab.json)
parallelized both the stable prefixes and wrapped windows with single-threaded
BLAS. Prefill throughput rose **3.14% at 321 tokens** and **4.04% at 577 tokens**,
and request latency fell 2.89% and 3.72%, respectively. All 16 requests matched
saved logits and greedy tokens. With [BLAS thread caps unset](results/2026-11-22-gfx1151-hy4-combined-mla-uncapped-ab.json),
the same change reduced prefill throughput by 1.80% at 321 tokens and 5.40%
at 577 tokens. All 16 uncapped requests matched within that run. Production
still uses serial attention.
A [rocBLAS attention screen](results/2026-11-21-gfx1151-hy4-rocblas-mla-screen.json)
measured 2.84× and 3.69× the host attention throughput at prompt offsets 224
and 480, including transfers and host softmax. It slowed to 0.78× at offset
zero. Outputs differed by up to 4.53e-6. The operator screen did not feed
candidate outputs into generation or measure request throughput. A [public
A/B](results/2026-11-21-gfx1151-hy4-rocblas-mla-ab.json) measured 4.58%
higher prefill throughput and 3.68% lower request latency at 545 prompt
tokens. All 16 requests repeated exactly within each arm and both arms
produced the same greedy tokens, but logits differed on the longer prompts.
The 65-token controls did not dispatch rocBLAS. A [teacher-forced check](results/2026-11-21-gfx1151-hy4-rocblas-mla-numerics.json)
reproduced the timing-run logits but found a maximum KL divergence of
0.42340 nats on the 2,061-token boundary trajectory, above the 0.05 limit.
Host attention remains the default. A [value-only rocBLAS screen](results/2026-11-22-gfx1151-hy4-rocblas-value-screen.json)
kept score calculation and softmax on the host. With transfers included, it
ran at 1.13× and 1.20× host operator throughput at offsets 224 and 480,
but at 0.83× at offset zero. The maximum absolute output difference was
3.58e-6. In the [public-generation comparison](results/2026-11-22-gfx1151-hy4-rocblas-value-ab.json),
value-only offload improved prefill throughput by 1.33% at 545 input tokens
and reduced whole-request latency by 1.21%. Greedy tokens matched in all
16 requests. Logits differed at 545 tokens; the 65-token controls stayed
on the host path and matched exactly. A [fixed-token replay](results/2026-11-22-gfx1151-hy4-rocblas-value-numerics.json)
matched all 171 top tokens, with a maximum KL divergence of 0.000929 nats.
On the 2,061-token trajectory, 30 of 540 sparse selections changed which
keys were selected, while replay and Engram lookups remained deterministic.
This is a numerical pilot, not production qualification. An [expanded replay](results/2026-11-22-gfx1151-hy4-rocblas-value-categories.json)
matched all 557 top tokens across four categories and held-out prompts. The
maximum KL divergence was 0.02656 nats: below the 0.05 ceiling but above the
0.02 review threshold. The [focused replay](results/2026-11-22-gfx1151-hy4-rocblas-value-outlier.json)
reproduced the outlier. The five leading tokens were the same, but the top
token's probability fell from 98.83% to 94.49%. The live cache was finite in
both runs. In an [18-task greedy comparison](results/2026-11-22-gfx1151-hy4-rocblas-value-tasks.json),
five responses finished and matched exactly. Both arms reached the
384-token cap on the other 13; 11 pairs matched up to the cap and two
pairs diverged before it. Both divergent pairs [finished with a larger budget](results/2026-11-22-gfx1151-hy4-rocblas-value-extended-tasks.json)
and reproduced their original prefixes. Both code answers contained a bad
expected result, and both Japanese answers discussed the three requested
tradeoffs but misstated attention cost. Eleven pairs still lack completed
responses. Host attention remains the default.

A [device-resident expert-chain experiment](results/2026-11-21-gfx1151-hy4-resident-experts-diagnostic.json)
improved decode by 3.83% but slowed prefill by 1.56% across four 65- and
129-token cases. Greedy IDs matched, but full logits differed. The default
is unchanged. A [decode-only follow-up](results/2026-11-21-gfx1151-hy4-resident-decode-diagnostic.json)
improved decode by 4.95% across four 129- and 513-token cases with exact
prefill logits. The [expanded numerical check](results/2026-11-21-gfx1151-hy4-resident-decode-numerics.json)
found a maximum KL divergence of 0.15149, above the 0.05 limit. Sparse
attention changed key order in 14 of 336 decode selections without changing
which keys were selected. Host activation remains the default.

At 512 input tokens, ROCm llama.cpp leads hipEngine by **14.90× in prefill**
and **1.75× in decode** (geometric means across four prompts). Both engines
ran the same GGUF files and token IDs three times, with 32 decode transitions
per request. All 33 greedy output IDs matched on each prompt; full-logit and
task-quality equivalence were not tested.

| Engine | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| hipEngine | 16.18–16.84 | 6.36–6.43 |
| llama.cpp (ROCm) | 244.41–248.61 | 10.99–11.38 |

[Inputs, timings, and engine identities](results/2026-11-21-gfx1151-hy4-activation-same-file-p512.json).
Against the [previous session](results/2026-11-21-gfx1151-hy4-head-pairrows-same-file-p512.json),
hipEngine throughput was 11.69% higher in prefill and 1.77% higher in decode.
The sessions differ by more than one optimization, so this does not isolate
the effect of activation scratch.

In a [separate batch-width sweep](results/2026-11-21-gfx1151-hy4-llama-width-sweep.json),
ROCm llama.cpp still led prefill by **5.13×** at the same 32-token chunk width
as hipEngine. The 32- and 512-token widths matched all greedy continuations;
at width 128, two of four prompts produced different continuations.
In a [hipEngine-only comparison](results/2026-11-22-gfx1151-hy4-prefill-width64.json),
64-token chunks reduced prefill throughput by 2.59% and increased request
latency by 1.41% at 65 and 545 input tokens. All 16 requests matched the
32-token baseline logits and greedy tokens. A [16-token comparison](results/2026-11-22-gfx1151-hy4-prefill-width16.json)
on the same host and prompt lengths reduced prefill throughput by 5.10% and
increased request latency by 3.25%. All 16 requests matched full logits and
all 33 greedy tokens. Production keeps 32-token chunks.
A [one-buffer RMS normalization comparison](results/2026-11-22-gfx1151-hy4-rms-buffer-ab.json)
matched full logits and greedy tokens in all 16 requests. Prefill
normalization took 0.54% less time, but prefill throughput fell 1.03%
and end-to-end latency rose 0.31%. Production keeps the original normalization.
A [residual update comparison](results/2026-11-22-gfx1151-hy4-prefill-residual.json)
matched all 16 requests but reduced prefill throughput by 2.38% and increased
request latency by 1.61%. Production keeps the allocating update.

A [phase trace](results/2026-11-21-gfx1151-hy4-llama-phase-profile.json)
of one 512-token prompt at width 32 shows 13,665 host/device copy events in
hipEngine prefill versus 485 in llama.cpp. The Q4_K projection kernels took
8.79 s in hipEngine and 2.90 s in llama.cpp. These traces locate bottlenecks;
the throughput table uses the unprofiled runs. A [second trace before
activation buffer reuse](results/2026-11-21-gfx1151-hy4-current-phase-profile.json) again
recorded 13,665 prefill copies and 8.80 s in Q4_K expert projections. A
separate instrumented run attributed 5.20 s to host attention and 4.20 s to
sigmoid. After activation scratch reuse, a [fresh trace](results/2026-11-22-gfx1151-hy4-post-activation-profile.json)
of the same prompt found 8.95 s in paired Q4_K expert kernels and the same
13,665 prefill copies. In a separate host profile, attention took 5.67 s
and expert activation took 2.75 s. Both replays matched the nine saved greedy
IDs; these are profiled phase timings, not throughput measurements. After
aligned header loads, the [same prompt profile](results/2026-11-22-gfx1151-hy4-post-header-profile.json)
recorded 8.51 s across 1,968 paired Q4_K kernel launches and again counted
13,665 prefill copies. A separate host profile measured 5.50 s for attention
and 2.58 s for expert activation. Both runs matched the saved greedy IDs.

A [dense Q8_0 operator screen](results/2026-11-21-gfx1151-hy4-dense-q8-mmq-diagnostic.json)
found a 1.10× geometric-mean speedup for three-plane tiled attention Q-B
projection, including packing and readback. All 12 cases improved; this is
not a request-level speedup. In a [public A/B](results/2026-11-21-gfx1151-hy4-qb-mmq-ab-diagnostic.json)
across four 129- and 513-token cases, the tiled path delivered 0.32% lower
prefill throughput. The default is unchanged.
A later [dense pipeline replay](results/2026-11-22-gfx1151-hy4-dense-q8-pipeline-screen.json)
measured 23.12% higher staged throughput for checked full-row addressing and
10.78% lower throughput for eight-row tiling. Both matched all 48 outputs
bit for bit. In [public generation](results/2026-11-22-gfx1151-hy4-dense-q8-checked-ab.json),
the checked kernel improved prefill by 3.41% and reduced request latency by
3.15% at 321 and 577 input tokens, with exact outputs in all 16 requests.
The [registered route](results/2026-11-22-gfx1151-hy4-dense-q8-checked-production.json)
improved prefill throughput by 3.32% and reduced request latency by 3.10%
on the same workloads. All 16 requests matched logits and greedy tokens,
and the default trace confirmed checked dispatch for complete row tiles.

A [device-resident forward](results/2026-11-24-gfx1151-hy4-device-resident-p512.json)
kept every activation on the GPU between projections, so a decode step queues
the whole forward and reads back only its logits. At 512 input tokens, prefill
rose from 26.12–26.35 to 39.50–40.38 tok/s (+52.2%) and decode from
6.69–6.78 to 13.12–13.68 tok/s (+101.2%). HipEngine outpaced llama.cpp in
decode on all twelve requests. All twelve greedy continuations matched,
including the three mixed-language requests that had diverged at token 17.
In a serialized kernel trace of one decode step, weight-reading projections
took about 63 of 72 ms, an average of roughly 170 GB/s against the 240 GB/s
this host streams. Wider prefill chunks did not help on their own: above 32
rows the dense projections fall back to a per-row kernel, and one 512-token
prompt took 37.9 s with 64-row chunks in the parity harness against 12.8 s
for the benchmarked 32-row route.

The [default eight-row attention output tile](results/2026-11-23-gfx1151-hy4-dense-rows8-production.json)
raised prefill throughput by 2.62% and reduced request latency by 1.63%
versus the four-row tile at 65 and 545 input tokens in an isolated run.
All 16 requests matched full logits and greedy tokens. Decode dispatch did not change.

## Qwen3.8 27B UD prefill experiments on Radeon 8060S

On host `gfx1151`, with one HTTP request, BF16 KV, no prefix reuse, and 128
outputs after a 4,096-token prompt, the cooperative IQ4_XS prefill kernel
raised prompt processing from **238.44–238.46 to 299.78 tok/s (+25.7%)**.
Whole-request time fell from 28.02–28.04 to 24.50 s, while post-prefill decode
stayed at about 11.74 transitions/s. All fixed-shape generated IDs matched in
the control/candidate/control comparison. These are same-host diagnostic
measurements on a pinned patch, not a release-wide performance or MTP parity
claim. [Protocol and results](results/2026-11-21-gfx1151-qwen38-ud-cooperative-prefill-diagnostic.json).

Sharing decoded Q5 weights then raised 4K prefill from **300.00–300.07 to
317.04 tok/s (+5.66% vs the faster control)** in a separate bracket. The
128-output request fell from 24.49–24.50 to 23.77 s. Decode stayed near 11.73
transitions/s, and all compared greedy output IDs matched. [Protocol and
results](results/2026-11-21-gfx1151-qwen38-ud-shared-q5-prefill.json).

In a separate 4,096-input, 32-output bracket, cooperative IQ4_NL, IQ3_S,
and Q3_K prefill raised prompt processing from **317.55–317.69 to 335.35
tok/s (+5.56% versus the faster control)**. Whole-request time fell from
15.56 to 14.88 s; post-prefill decode stayed near 11.71 transitions/s. The
candidate preserved the parent’s greedy IDs in plain and speculative modes.
On one 32-output prompt, both revisions’ speculative outputs differed from
plain decode. [Protocol and results](results/2026-11-22-gfx1151-qwen38-ud-cooperative-iq-tail.json).

Staging FP16 activations for the same cooperative IQ4_XS kernel raised
4K prefill from **328.90–329.19 to 335.66 tok/s (+1.96% versus the faster
control)** in a separate 32-output bracket. Median request time fell from
15.10–15.11 to 14.86 s. All 54 fixed-shape outputs matched, and three-token
speculation matched plain greedy IDs on all 18 prompts in a separate
1,290-token check. [Protocol and results](results/2026-11-22-gfx1151-qwen38-ud-iq4xs-f16-staging.json).

The default paired-column Q5 loader raised 4K prefill from **333.57 to
347.61 tok/s (+4.21%)** and cut the 32-output HTTP request from 14.92 to
14.42 s (−3.35%) versus the faster control. All 90 timed responses matched
the greedy reference; a separate GPU trace confirmed default dispatch.
[Protocol and results](results/2026-11-22-gfx1151-qwen38-ud-q5-paired-prefill.json).

Using the 256-row fused Q5 gate/up tile raised 4K prefill from **347.92 to
358.81 input tok/s (+3.13% versus the faster control)** in the ordinary
server. All 30 timed responses matched the reference token IDs and finish
reasons, and a separate trace confirmed all 144 fused Q5 launches used the
wider tile. [Protocol and results](results/2026-11-22-gfx1151-qwen38-ud-q5-dual-prefill.json).

The strict Q3_K prefill pin and the automatic gated delta-net (GDN) route
stay in place. Compensated Q3_K accumulation improved the projection against
FP64 but still missed KL limits against the reconstructed historical reference.
GDN cluster8 passed the 18-prompt, 4,096-token numerical check, but its override
sent ragged two-request prefill through the slower exact fallback.
[Qualification results](results/2026-11-25-gfx1151-qwen38-ud-q3-gdn-qualification.json).

Removing the strict pin on the layer-0 Q3_K projection raised 4,096-token
prefill from **443.06 to 463.61 input tok/s (+4.64% versus the faster
control)** and 1,290-token budget-three prefill from **365.60 to 378.90 tok/s
(+3.64%)**. Whole-request rates rose 3.63% and 2.35%. All 18 outputs at
4,096 tokens matched; budget-three outputs changed at one near-tie at 1,290
tokens and three at short length. The route passes the 512-token
teacher-forced gate (mean KL 1.88e-4, 1169/1170 top-1).
[Gate and bracket](results/2026-11-25-gfx1151-qwen38-ud-q3-unpin.json).

Running the clustered gated delta-net recurrence on prefill chunks of at
least 256 tokens raised 4,096-token prefill from **461.93 to 473.77 input
tok/s (+2.51% versus the faster control)** and 1,290-token budget-three
prefill from **377.54 to 385.76 tok/s (+2.16%)**. Whole-request rates rose
1.94% and 1.51%. Short prompts keep the previous route and identical
output; one 4,096-token output changed at a near tie.
[Gate and bracket](results/2026-11-28-gfx1151-qwen38-ud-gdn-cluster8.json).

## Qwen3.8 Q5 verifier tiles — Radeon 8060S

Qwen3.8-27B `UD-Q4_K_M`, physical host **gfx1151 / Radeon 8060S**, production
profile, BF16 KV, MTP budget 3, prefix cache off, one request and 64 greedy
outputs. Public-library category/heldout comparison with fresh sessions and
parent/candidate/candidate/parent ordering after a warmup each:

| Q5 wide-shape selection | Mean whole-request suite wall |
| --- | ---: |
| Previous selection | 63.453 s |
| Eight-column tiles at both added wide shapes | 62.700 s |

Wall is **1.19% lower**, every category improves, and output IDs and speculative
controls match across arms/repeats. The baseline already includes the IQ4 change
below. [Commands, shape screen and validation](results/2026-11-12-gfx1151-q5-col8/NOTES.md).

## Qwen3.8 IQ4 verifier tile — Radeon 8060S

Qwen3.8-27B `UD-Q4_K_M`, physical host **gfx1151 / Radeon 8060S**, production
profile, BF16 KV, MTP budget 3, prefix cache off, one request and 64 greedy
outputs. Public-library ten-category-prompt plus eight-heldout comparison,
fresh parent/candidate/candidate/parent sessions after a warmup each:

| IQ4 output columns per block | Mean whole-request suite wall |
| --- | ---: |
| Eight | 64.804 s |
| Four | 63.483 s |

Wall is **2.04% lower**, with every category improving and identical output IDs,
acceptance counts and fallback reasons across arms/repeats. Scalar decode is
unchanged. [Commands, numerical checks and hardware counters](results/2026-11-12-gfx1151-iq4-col4/NOTES.md).

## Qwen3.8 rollback snapshot batching — Radeon 8060S

Qwen3.8-27B `UD-Q4_K_M`, physical host **gfx1151 / Radeon 8060S**, production
profile, BF16 KV, MTP budget 3, prefix cache off, one request and 64 greedy
outputs. Same-resident-session public-library diagnostic over ten category
prompts plus eight held-outs, loop/batch/batch/loop order after warmup:

| Snapshot execution | Mean suite wall |
| --- | ---: |
| Per-state copy loop | 63.790 s |
| Pointer-table copy | 62.838 s |

Whole-request wall is **1.49% lower**, with matching output IDs and checked
speculative controls across arms/repeats. Fresh-session comparisons exposed
acceptance-count variation in both paths and failed control repeatability;
this result does not establish a fresh-session speedup or resolve that issue.
[Protocol, failed comparisons, byte checks and commands](results/2026-11-12-gfx1151-snapshot-copy/NOTES.md).

## PARO October 23 numerical diagnostic — W7900

The October 23 production B1 fast/raw-D24 snapshot reported
`general_ja_explain` mean/p95/p99 KL of 0.00272/0.01246/0.03527 against
0.001/0.005/0.02, with an identical focused repeat. All 720 timed generated
IDs and ten public API pairs matched AR. The snapshot withdrew the MTP
headline without changing runtime defaults and called for a full raw-D24
`mtp_paro_verifier_numerics.py` rerun before refreshing it. Subsequent local
commits repaired attention dispatch and diagnostic reporting; this archived
observation is not a fresh verdict on the synchronized branch.
[Original artifact](results/2026-10-23-w7900-paro-mtp-refresh.json).

## PARO public draft depths — W7900, October 24

This snapshot records the October 24 depth experiment before subsequent
correctness repairs and integration with upstream's depth-two default. It is
not a statement of the synchronized branch's defaults or correctness status.

Qwen3.6-35B-A3B packed PARO W4 + BF16 MTP, **epyc / Radeon Pro W7900**,
production profile, BF16 KV, one active request, greedy with EOS ignored.
One warmup and two measured repetitions rotate true AR and draft depths
1/2/3 in one public-library owner. Complete-request rates pool ten category
prompts (27–59 inputs), including prompt and provider work; not decode-only.

| Outputs | True AR tok/s | B1 tok/s | B2 tok/s | B3 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 79.34 | 78.60 | 78.36 | 76.63 |
| 129 | 99.84 | 110.98 | 115.82 | 118.55 |

At 129 outputs, B3 improves over B1 by 6.8%; selected on the six training
prompts, it reaches 117.24 versus B1's 111.44 tok/s on the four heldout prompts.
It loses to B1 on the Japanese category and at 25 outputs, so default depth
stays 1. Explicit `speculative_candidate_budget=2` or `3` now executes that
depth. At 4096 inputs / 129 outputs, B1/B2/B3 reach 35.00/35.38/35.39 tok/s
versus AR's 45.55.

All 90 cases repeat exact IDs within each arm and balance output accounting;
27 blocking/stream comparisons and the live provider-state gate pass. This
is not cross-arm numerical approval: production outputs can differ from AR,
with additional B2 differences on Japanese prompts. A separate strict screen
reproduces an inherited code129 mismatch at output index 89 for every depth;
the pre-depth commit produces identical AR and B1 sequences. The earlier
Japanese production strict-teacher finding also remains open. No MTP quality
or new topline claim follows.
[Protocol, category splits, samples, failures and source snapshots](results/2026-10-24-w7900-paro-public-depths.json).

## PARO provider prompt and attention — W7900, October 24

This snapshot precedes the later numerical diagnostic repairs; its observations
apply to the source versions recorded in the linked artifact.

Qwen3.6-35B-A3B packed PARO W4 + BF16 MTP, host **epyc / Radeon Pro W7900**,
production profile, BF16 KV, one active request, greedy fixed-length outputs.
One warmup and two measured repetitions per case rotate true AR, the previous
provider, KV-only prompt priming, and KV-only priming plus staged attention in
one public-library owner. Rates below include the complete request, not just
decode. The short-prompt rows pool all ten category prompts (27–59 inputs);
the 4K rows use one padded code prompt.

| Inputs | Outputs | True AR tok/s | Previous MTP tok/s | New MTP tok/s |
| --- | ---: | ---: | ---: | ---: |
| Natural prompts | 25 | 78.64 | 76.03 | 77.11 |
| Natural prompts | 129 | 98.96 | 109.87 | 110.84 |
| 4096 | 25 | 13.96 | 1.46 | 10.30 |
| 4096 | 129 | 45.65 | 6.93 | 34.84 |

Non-final prompt rows now append only their needed K/V; the final row still
runs the full provider. Attention from 128 cached rows uses parallel scores
with the parent's reduction, softmax and value-sum order. All 90 comparisons,
including 127/128/257/512/4096 context probes, preserve the previous provider's
IDs and acceptance schedules. The long-prompt gain is primarily prompt work
removed, not a faster target verifier; MTP still trails AR at 4K. These are
diagnostic timings: the existing Japanese strict-teacher numerical failure is
not repaired and no MTP quality or new topline claim follows.
[Protocol, samples, correctness and source snapshots](results/2026-10-24-w7900-paro-provider-exact.json).

## 24 GB context table before the October 21 serving refresh

The earlier product summary combined different Qwen3.8-27B `Q4_K_M`
execution routes on a 24 GB `gfx1100` GPU. These are historical capacity and
quality observations, not the current HTTP serving matrix:

| KV configuration | Max context | Top-1 agreement vs BF16 | Mean row-KL |
| --- | ---: | ---: | ---: |
| BF16 KV | 40,960 | — | — |
| DMS BF16 | 73,728 | — | — |
| Direct-INT8 KV | 131,072 | 91.4% | 0.188 |
| DMS INT8 | 232,448 | 100% | 0.001 |

The historical summary reported that direct INT8 failed 9 of 11 quality prompts
and recommended DMS INT8 for long context. The DMS capacity row used a private,
MTP-off layer-outer route, not the resumable server. See the
[DMS analysis](../docs/reference/DMS-ANALYSIS.md),
[direct-route capacity](results/2026-09-09-rx7900xtx-gguf-int8-direct-prefill-capacity.json),
[DMS alias ladder](results/2026-09-08-rx7900xtx-dms-int8-hidden-alias-ladder.json),
and [serving-accounting comparison](results/2026-10-20-xtx-serving-checkpoint-accounting.json).

## Earlier benchmark notebook

Last updated: 2026-08-22 (corrects the Qwen3.8-27B DFlash2 diagnostic row's loss attribution: MTP B3 acceptance is 2.85 tokens/cycle, not 3.85 verify rows).

The clean `ca241dae` rerun on Radeon 8060S, ROCm `7.13.0a20260411`, and
RADV/Mesa `26.1.2` retains 22 comparisons: 11 families in both
`serial_latency` and `independent_throughput`. Every exact requested matrix and
timed sequence passes correctness and has `performance_claim=true`. Ratios are
Vulkan/HIP burst GPU speedup (`HIP time / Vulkan time`); above `1.0x` favors
Vulkan.

| Family | Serial V/H | Independent V/H |
| --- | ---: | ---: |
| Dispatch/grid | `1.162x-16.789x` | `1.116x-150.459x` |
| Geometry | `0.677x-0.988x` | `4.133x-7.708x` |
| Reduction | `0.689x-0.981x` | `4.246x-7.502x` |
| Memory/waitcnt | `0.869x-1.071x` | `1.077x-1.370x` |
| Packed dot | `3.052x-3.243x` | `3.840x-4.272x` |
| VOPD | `1.031x-1.200x` | `1.040x-1.110x` |
| Sampler top-1/top-k8 | `0.507x-1.134x` | `2.461x-5.646x` |
| Two-stage reduction | `0.682x-0.934x` | `1.087x-1.466x` |

Production combined paths favor HIP in every serialized row: Q4 selected-dual
is `0.922x-0.973x`, Q6 selected-down X8 is `0.549x`, and dense Q8_0 is
`0.540x-0.903x`. Independent combined rows are Q4 `0.911x-0.978x`, Q6
`0.587x`, and dense Q8_0 `0.558x-1.144x`, with only three small `768x2048`
dense rows favoring Vulkan. The pre-v2 Q4 Vulkan win, Q4 amortization count,
geometry/reduction latency magnitudes, and sampler `12.75x-26.94x` headline are
withdrawn. Q6 lm-head remains unratioed because the HIP and Vulkan paths use
different math/layouts. Current artifact:
[`2026-07-10-hip-vulkan-timing-v2-bounded.json`](micro/results/gfx1151/strix-halo/2026-07-10-hip-vulkan-timing-v2-bounded.json).
Interpretation and exact matrices are in
[`docs/reference/HIP-vs-VULKAN.md`](../docs/reference/HIP-vs-VULKAN.md).

### Withdrawn Pre-v2 HIP/Vulkan Rollup

The following block preserves the 2026-07-08 notebook. Its cross-backend timing
ratios are legacy overlap hypotheses and are not current benchmark evidence.

Dispatch/grid floor: at N=941 one-block, Vulkan command-buffer replay is
**0.043621 us/dispatch** versus HIP tiny direct **2.0087 us** and HIP graph
**1.8069 us** (**46.0x / 41.4x**), but the gap narrows to **1.10x / 1.09x**
at 8192 blocks; classification **runtime_dispatch**, not `compiler_aco`.
F32 GEMV geometry sweep: repeat-shifted matched rows all pass CPU oracle, HIP
and Vulkan both prefer wg256, and Vulkan remains **5.79x-14.03x** faster on
best-native rows; classification **diagnostic_unclassified**. Geometry ISA/stat
extraction at K=2048 rows=1 wg64/wg256 shows HIP has actual **18 SGPR / 11
VGPR**, **0 scratch/spills**, wave32, and **2 VOPD** instructions, while RADV
shaderstats reports official **108 SGPR / 12 VGPR**, **0 scratch/spills**,
wave64, and **0 VOPD**; this rules out a simple missed-HIP-VOPD,
HIP-spill, or missing-RADV-allocation-data explanation but does not prove
`compiler_aco`. VOPD scheduling sweep: HIP emits VOPD in every
retained row, RADV emits **0 VOPD** in every retained final shader
disassembly, and Vulkan is only modestly faster on independent-8/mixed/dequant
rows while HIP is faster on independent-2/4 and dependent-4; this is a negative
result for the "ACO wins through VOPD" hypothesis.
Memory/waitcnt sweep: device-memory load rows all pass sampled CPU oracle;
Vulkan is **1.02x-2.25x** faster across retained rows, with most wins in
coalesced, strided, and interleave
rows while gather is essentially tied (**1.02x**). HIP reports wave32 and
**0 scratch/spills**; RADV shaderstats reports wave64, official
**12/24/48 VGPR buckets**, **108 SGPR**, and **0 scratch/spills**. Classified
**diagnostic_unclassified**: strong memory-side evidence, but not a clean
`compiler_aco` proof because the first memory-heavy production transfer check
is negative; fixed-shape and wave64 controls below do not close the synthetic
gap.
Packed dot-path sweep: q8 signed, q4 unsigned-byte by signed-q8, q6
zero-corrected, and scalar q4 rows all pass exact sampled CPU oracle; HIP and
RADV both emit final dot4 instructions in q8/q4/q6 rows, HIP reports
**0 scratch/spills**, and Vulkan remains **3.28x-3.42x** faster, including
scalar dequant. Classified **diagnostic_unclassified**: this rules out missed
HIP dot4; after wave64 controls, the remaining likely causes are
fixed-shape/surrounding scheduling or layout/activation quantization economics.
HIP wave64 controls: dot-path wave64 is **1.007x-1.061x slower** than HIP
wave32 and still trails same-commit Vulkan by **2.63x-3.55x**;
memory/waitcnt wave64 is mixed, leaves Vulkan faster on most rows, and regresses
gather by **6.35x** versus HIP wave32.
HIP fixed-shape controls: dot fixed-block indexing is **0.993x-1.000x** versus
same-commit runtime HIP and still trails Vulkan by **3.31x-3.43x**;
memory fixed-block indexing is mixed (**0.906x-1.290x** fixed/runtime) and
Vulkan remains faster on every row (**1.04x-2.36x**); fixed-workgroup geometry
improves some HIP wg256 rows by up to **6.3%**, but Vulkan still leads
best-native geometry by **5.56x-14.03x**.
HIP fixed-wave64 geometry controls: forcing wave64 while also specializing
fixed workgroup sizes makes HIP **1.13x-1.23x slower** than fixed wave32 on
best-native rows, and Vulkan remains **6.31x-16.18x faster** than HIP
fixed-wave64. HIP fixed-wave64 reports wave64, **11 VGPR / 20 SGPR**,
**0 scratch/spills**, and **0 VOPD** for K=2048 rows=1 wg64/wg256. Classified
**diagnostic_unclassified**; wave mode is not the missing f32 geometry switch.
LDS/barrier/subgroup/accumulator reduction controls: one-row K=512/2048/8192
rows all pass the CPU oracle. HIP extra-barrier is only **1.002x-1.028x**
slower than HIP LDS, HIP wave-shuffle is flat versus HIP LDS
(**0.991x-1.005x**), Vulkan extra-barrier is flat versus Vulkan LDS
(**0.991x-1.005x**), and Vulkan subgroup is mostly flat to modestly slower
than Vulkan LDS (**0.984x-1.132x**). Matched Vulkan LDS remains
**8.19x-14.55x faster** than matched HIP LDS. The accumulator extension adds
wg32/wg64/wg256 4/8/16 lane-local accumulators: HIP accumulators are mostly
slower than HIP LDS (**1.02x-2.40x**), while matched Vulkan accumulator rows
remain **9.57x-15.81x faster** than HIP. Reduction topology and accumulator
count are not the missing f32 geometry switch. True two-stage block-partial
plus final-reduce rows at K=8192/32768/65536, rows 1/4/8, wg128/wg256, and
split_count 2/4/8 also pass CPU correctness across all 54 matched rows; the
Vulkan/HIP speedup range is **0.690x-1.118x**, median **0.835x**, with only
3/54 rows above parity. This closes true two-stage reduction as another
negative Vulkan-backend result on gfx1151.
Sampler argmax diagnostics: rows **1/4/8**, vocab **32768**, and workgroups
**64/128/256** all pass CPU oracles on HIP and Vulkan for deterministic top-1
and top-k8. Vulkan is **12.75x-26.94x** faster across matched top-1 rows and
**12.79x-25.93x** faster across matched top-k8 rows. Both backends prefer
wg256 for best-native top-k8 rows, where HIP measures
**132.701/135.923/162.030 us** versus Vulkan **5.7205/5.9910/12.6654 us** for
rows 1/4/8. HIP reports no scratch/spills and emits VOPD in both sampler
variants; RADV reports no scratch/spills and **0 VOPD**. Classified
**diagnostic_unclassified**: a real exposed-bucket argmax lead, not stochastic
sampling or fused lm-head+sample integration.
HIP q8_1 real-slice layout controls: Q4_K selected-dual gate/up q8_1
quantize+dp4a is **2.77x** faster than raw selected-dual, and Q6_K
selected-down X8 q8_1 quantize+dp4a is **1.68x** faster than production T16
float; q8_1 quantization itself is only **0.0025-0.0027 ms** in these slices.
Matched Vulkan Q6_K X8 selected-down real-slice probe: best Vulkan local_size=64
passes full CPU correctness but measures **0.03076 ms** prequantized dot and
**0.03217 ms** quantize+dot versus retained HIP **0.01665 ms** and
**0.01925 ms**; Vulkan is **1.85x** slower on dot and **1.67x** slower on the
combined path. RADV final dot shader has **9** final dot4 instructions,
subgroup size **64**, **0 VOPD**, official **48 VGPR / 108 SGPR** with
**0 scratch/spills**, **89** waitcnt-family instructions, and **82** buffer
loads. Targeted HIP/RADV ISA comparison for the same Q6 slice shows HIP also
emits **9** dot4 instructions with **0 scratch/spills**, but HIP is wave32 with
**30 SGPR / 51 VGPR**, **599** static instructions, **39** waitcnt-family
instructions, and **51 VOPD**, while RADV is wave64 with official
**108 SGPR / 48 VGPR**, **1117** static instructions, **89** waitcnt-family
instructions, and **0 VOPD**. This is a negative production-transfer result for
the broad synthetic memory/waitcnt claim.
Matched Vulkan Q4_K selected-dual gate/up real-slice probe: best Vulkan
local_size=64 passes full CPU correctness and measures **0.29607 ms**
prequantized dot and **0.29238 ms** quantize+dot versus retained HIP
**0.34638 ms** and **0.34582 ms**; Vulkan is **1.17x** faster on dot and
**1.18x** faster on the combined path. RADV final dot shader has **3** final
dot4 instructions, subgroup size **64**, **0 VOPD**, official
**48 VGPR / 108 SGPR** with **0 scratch/spills**, **26** waitcnt-family
instructions, and **22** buffer loads. This is retained as slice-specific
`real_slice_probe`, not broad `compiler_aco`. Targeted HIP/RADV ISA comparison
for the same Q4 slice shows HIP also emits **3** dot4 instructions with
**0 scratch/spills**, and emits **4 VOPD** where RADV emits **0 VOPD**. HIP's
dot shader has **31 SGPR / 22 VGPR**, **564** static instructions, and **35**
waitcnt-family instructions versus RADV official **108 SGPR / 48 VGPR**,
**526** static instructions, and **26** waitcnt-family instructions. The Q4
lead is therefore not missing HIP dot4, HIP spills, or RADV VOPD pairing; it is
a narrower scheduling/source/reduction lead to investigate only if it changes
backend or HIP implementation priority.
Q4_K Vulkan setup/amortization probe: instrumented local_size=64 rerun passes
full CPU correctness and keeps the steady-state win at **0.292745 ms**
prequantized dot and **0.293117 ms** quantize+dot versus retained HIP
**0.34638 ms** and **0.34582 ms**. Standalone backend setup before steady
replay is **47.8645 ms**, dominated by **25.3268 ms** synthetic host staging
and **17.4106 ms** Vulkan instance/device setup; pipeline creation is only
**0.1736 ms**, device upload **3.4389 ms**, descriptor setup **0.0171 ms**,
and command recording **0.0639 ms**. If all measured setup is charged to the
Q4 quantize+dot delta, breakeven is about **908 calls**. Classified as a
bounded setup probe: useful only with persistent pipelines and resident buffers,
not a one-shot-call or production-backend win.
Dense Q8_0 real-slice probe: raw GGUF Q8_0 dense q8_1+dp4a shapes
**768x2048**, **2048x2048**, and **2048x6144** with rows **1/4/8** and
row_tile **1/4** all pass CPU correctness on HIP and Vulkan. Across 54 matched
rows, Vulkan/HIP speedup ranges from **0.279x-1.120x** for quantize+dot and
**0.238x-1.169x** for prequantized dot. Vulkan only wins useful smaller
**768x2048** cases; larger rows favor HIP, for example **2048x2048 rows=4
row_tile=4** is Vulkan **0.863x** combined and **2048x6144 rows=8 row_tile=4**
is Vulkan **0.707x** combined. Classified `real_slice_probe`; closes dense
Q8_0 as mostly negative for Vulkan on current gfx1151 data.
Q6_K lm-head rowtile diagnostic: HIP BF16 x Q6_K T16 rowtile chunks and Vulkan
Q6_K X8 q8_1+dp4a full-output rows both pass their own correctness gates
(HIP 6/6, Vulkan 18/18). This is not bit-identical cross-backend math/layout,
but it tests whether the existing Vulkan Q6 X8 shader is a plausible lm-head
target. Across 18 matched rows for shapes **2048x32768** and **2048x152064**,
rows **1/4/8**, and Vulkan local_size **64/128/256**, Vulkan/HIP speedup is
**0.367x-1.058x** for quantize+dot and **0.367x-1.112x** for prequantized dot.
Vulkan only wins the smaller **2048x32768 rows=1** case (**1.058x** combined);
full-vocab rows=1 is near parity/slower (**0.970x** combined), and rows=4/8
strongly favor HIP. Classified `real_slice_probe`; closes q6 lm-head rowtile as
mostly negative for the current Vulkan X8 target on gfx1151.
Artifacts:
[`micro/results/gfx1151/strix-halo/sampler-argmax-comparison.json`](micro/results/gfx1151/strix-halo/sampler-argmax-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-sampler-argmax.json`](micro/results/gfx1151/strix-halo/hip-sampler-argmax.json),
[`micro/results/gfx1151/strix-halo/vulkan-sampler-argmax.json`](micro/results/gfx1151/strix-halo/vulkan-sampler-argmax.json),
[`micro/results/gfx1151/strix-halo/sampler-topk8-comparison.json`](micro/results/gfx1151/strix-halo/sampler-topk8-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-sampler-topk8.json`](micro/results/gfx1151/strix-halo/hip-sampler-topk8.json),
[`micro/results/gfx1151/strix-halo/vulkan-sampler-topk8.json`](micro/results/gfx1151/strix-halo/vulkan-sampler-topk8.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-integration.json`](micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-integration.json),
[`micro/results/gfx1151/strix-halo/q4-selected-dual-real-slice-isa-comparison.json`](micro/results/gfx1151/strix-halo/q4-selected-dual-real-slice-isa-comparison.json),
[`micro/results/gfx1151/strix-halo/q4-selected-dual-real-slice-hip-vulkan-comparison.json`](micro/results/gfx1151/strix-halo/q4-selected-dual-real-slice-hip-vulkan-comparison.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a.json`](micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-ls128.json`](micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-ls128.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-ls256.json`](micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-ls256.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-isa-stats.json`](micro/results/gfx1151/strix-halo/vulkan-real-q4-selected-dual-q8_1-dp4a-isa-stats.json),
[`micro/results/gfx1151/strix-halo/q6-x8-real-slice-hip-vulkan-comparison.json`](micro/results/gfx1151/strix-halo/q6-x8-real-slice-hip-vulkan-comparison.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a.json`](micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a-ls128.json`](micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a-ls128.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a-ls256.json`](micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a-ls256.json),
[`micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a-isa-stats.json`](micro/results/gfx1151/strix-halo/vulkan-real-q6-selected-down-x8-q8_1-dp4a-isa-stats.json),
[`micro/results/gfx1151/strix-halo/q6-x8-real-slice-isa-comparison.json`](micro/results/gfx1151/strix-halo/q6-x8-real-slice-isa-comparison.json),
[`micro/results/gfx1151/strix-halo/q8-0-dense-real-slice-comparison.json`](micro/results/gfx1151/strix-halo/q8-0-dense-real-slice-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-q8-0-dense-real-slice.json`](micro/results/gfx1151/strix-halo/hip-q8-0-dense-real-slice.json),
[`micro/results/gfx1151/strix-halo/vulkan-q8-0-dense-real-slice.json`](micro/results/gfx1151/strix-halo/vulkan-q8-0-dense-real-slice.json),
[`micro/results/gfx1151/strix-halo/environment-q8-0-dense.json`](micro/results/gfx1151/strix-halo/environment-q8-0-dense.json),
[`micro/results/gfx1151/strix-halo/q6-lm-head-rowtile-comparison.json`](micro/results/gfx1151/strix-halo/q6-lm-head-rowtile-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-q6-lm-head-rowtile.json`](micro/results/gfx1151/strix-halo/hip-q6-lm-head-rowtile.json),
[`micro/results/gfx1151/strix-halo/vulkan-q6-lm-head-rowtile-probe.json`](micro/results/gfx1151/strix-halo/vulkan-q6-lm-head-rowtile-probe.json),
[`micro/results/gfx1151/strix-halo/environment-q6-lm-head-rowtile.json`](micro/results/gfx1151/strix-halo/environment-q6-lm-head-rowtile.json),
[`micro/results/gfx1151/strix-halo/hip-real-q4-selected-dual-q8_1-dp4a.json`](micro/results/gfx1151/strix-halo/hip-real-q4-selected-dual-q8_1-dp4a.json),
[`micro/results/gfx1151/strix-halo/hip-real-q6-selected-down-x8-q8_1-dp4a.json`](micro/results/gfx1151/strix-halo/hip-real-q6-selected-down-x8-q8_1-dp4a.json),
[`micro/results/gfx1151/strix-halo/dot-path-fixed-block-comparison.json`](micro/results/gfx1151/strix-halo/dot-path-fixed-block-comparison.json),
[`micro/results/gfx1151/strix-halo/memory-waitcnt-fixed-block-comparison.json`](micro/results/gfx1151/strix-halo/memory-waitcnt-fixed-block-comparison.json),
[`micro/results/gfx1151/strix-halo/geometry-sweep-fixed-workgroup-comparison.json`](micro/results/gfx1151/strix-halo/geometry-sweep-fixed-workgroup-comparison.json),
[`micro/results/gfx1151/strix-halo/geometry-sweep-fixed-workgroup-wave64-comparison.json`](micro/results/gfx1151/strix-halo/geometry-sweep-fixed-workgroup-wave64-comparison.json),
[`micro/results/gfx1151/strix-halo/geometry-sweep-fixed-wave64-delta.json`](micro/results/gfx1151/strix-halo/geometry-sweep-fixed-wave64-delta.json),
[`micro/results/gfx1151/strix-halo/hip-geometry-isa-stats-fixed-wave64.json`](micro/results/gfx1151/strix-halo/hip-geometry-isa-stats-fixed-wave64.json),
[`micro/results/gfx1151/strix-halo/geometry-isa-stats-fixed-wave64-comparison.json`](micro/results/gfx1151/strix-halo/geometry-isa-stats-fixed-wave64-comparison.json),
[`micro/results/gfx1151/strix-halo/reduction-sweep.json`](micro/results/gfx1151/strix-halo/reduction-sweep.json),
[`micro/results/gfx1151/strix-halo/reduction-accum-sweep.json`](micro/results/gfx1151/strix-halo/reduction-accum-sweep.json),
[`micro/results/gfx1151/strix-halo/environment-reduction-accum.json`](micro/results/gfx1151/strix-halo/environment-reduction-accum.json),
[`micro/results/gfx1151/strix-halo/dot-path-wave64-comparison.json`](micro/results/gfx1151/strix-halo/dot-path-wave64-comparison.json),
[`micro/results/gfx1151/strix-halo/memory-waitcnt-wave64-comparison.json`](micro/results/gfx1151/strix-halo/memory-waitcnt-wave64-comparison.json),
[`micro/results/gfx1151/strix-halo/dot-path-comparison.json`](micro/results/gfx1151/strix-halo/dot-path-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-dot-path.json`](micro/results/gfx1151/strix-halo/hip-dot-path.json),
[`micro/results/gfx1151/strix-halo/vulkan-dot-path.json`](micro/results/gfx1151/strix-halo/vulkan-dot-path.json),
[`micro/results/gfx1151/strix-halo/memory-waitcnt-comparison.json`](micro/results/gfx1151/strix-halo/memory-waitcnt-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-memory-waitcnt.json`](micro/results/gfx1151/strix-halo/hip-memory-waitcnt.json),
[`micro/results/gfx1151/strix-halo/vulkan-memory-waitcnt.json`](micro/results/gfx1151/strix-halo/vulkan-memory-waitcnt.json),
[`micro/results/gfx1151/strix-halo/vopd-sweep-comparison.json`](micro/results/gfx1151/strix-halo/vopd-sweep-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-vopd-sweep.json`](micro/results/gfx1151/strix-halo/hip-vopd-sweep.json),
[`micro/results/gfx1151/strix-halo/vulkan-vopd-sweep.json`](micro/results/gfx1151/strix-halo/vulkan-vopd-sweep.json),
[`micro/results/gfx1151/strix-halo/geometry-isa-stats-comparison.json`](micro/results/gfx1151/strix-halo/geometry-isa-stats-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-geometry-isa-stats.json`](micro/results/gfx1151/strix-halo/hip-geometry-isa-stats.json),
[`micro/results/gfx1151/strix-halo/vulkan-geometry-isa-stats.json`](micro/results/gfx1151/strix-halo/vulkan-geometry-isa-stats.json),
[`micro/results/gfx1151/strix-halo/geometry-sweep-comparison.json`](micro/results/gfx1151/strix-halo/geometry-sweep-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-geometry-sweep.json`](micro/results/gfx1151/strix-halo/hip-geometry-sweep.json),
[`micro/results/gfx1151/strix-halo/vulkan-geometry-sweep.json`](micro/results/gfx1151/strix-halo/vulkan-geometry-sweep.json),
[`micro/results/gfx1151/strix-halo/dispatch-floor-comparison.json`](micro/results/gfx1151/strix-halo/dispatch-floor-comparison.json),
[`micro/results/gfx1151/strix-halo/hip-dispatch-floor.json`](micro/results/gfx1151/strix-halo/hip-dispatch-floor.json),
[`micro/results/gfx1151/strix-halo/vulkan-dispatch-floor.json`](micro/results/gfx1151/strix-halo/vulkan-dispatch-floor.json).)

### Other Recent Benchmark Notes

Prior 2026-07-07 note: W7900/GPU0 README refresh `20260707-104756`:
current PARO 5-run medians are stable-to-slightly-up versus the prior refresh,
while current GGUF Q4_K_M eager resident rows supersede the retired graph-replay
rows and run the correctness-first GDN decode-order prefill fallback, measuring
**653.98/35.84 tok/s** at 512/128 and **490.29/35.43 tok/s** at 128K/128. Full
artifacts are under
`benchmarks/results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-*`.

Prior 2026-07-06 note: hipEngine GGUF server MTP deferred verifier scatter:
current retained bw5 server c=1 is
**41.13 AR / 45.38 MTP tok/s**, replacing the stale zero-window pooled MTP c=1
diagnostic (**34.44 tok/s**) in the natural24 serving table. MTP now scales
**45.38 -> 79.61 tok/s** from c=1 to c=8 (**1.75x**), while AR scales
**41.13 -> 81.94 tok/s** (**1.99x**). The packed target verifier now defers
state scatter and commits only accepted rows after the acceptance decision,
while reset invalidates packed verifier write-position metadata so startup
warmup cannot leak stale packed KV into the first real request. Retained
natural24 MTP moves **70.06/77.29/76.46 -> 70.53/78.76/79.61 tok/s** at
c=2/c=4/c=8. Same-server AR remains
**66.39/82.46/81.94 tok/s**; the full-access retry4 validation measured
**66.34/82.53/82.09 tok/s**, confirming the retained AR c>N row within normal
variance. MTP now beats AR at c=2 and trails by about 3.7 tok/s at c=4 and
2.3 tok/s at c=8. The
warmed c=8 row has `draft=165`, `accepted=141`, accept
rate **0.8545**, and **250** target verifier rows. Versus the no-WMMA verifier
row, c=8 `slots_verify_phase_ms` drops **7236.054 -> 5551.690 ms** and packed
verifier total drops **7142.328 -> 5488.058 ms**; verifier scatter drops from
the rowtile baseline **53.900 -> 3.436 ms**. LM-head/sample falls
**5202.328 -> 4211.088 ms** but remains the largest exposed verifier bucket.
Rows 7/8/12 are covered by the HIP rowtile correctness gate against per-row
decode. See
[`2026-07-05-hipengine-server-ar-natural24-c2-bw5-packed-streamchunks-rerun.json`](results/2026-07-05-hipengine-server-ar-natural24-c2-bw5-packed-streamchunks-rerun.json),
[`2026-07-05-hipengine-server-ar-natural24-c4-bw5-packed-streamchunks-rerun.json`](results/2026-07-05-hipengine-server-ar-natural24-c4-bw5-packed-streamchunks-rerun.json),
[`2026-07-05-hipengine-server-ar-natural24-c8-bw5-packed-streamchunks-rerun2.json`](results/2026-07-05-hipengine-server-ar-natural24-c8-bw5-packed-streamchunks-rerun2.json),
[`2026-07-05-hipengine-server-ar-natural24-c2-bw5-packed-prefill-finalrows-rerun.json`](results/2026-07-05-hipengine-server-ar-natural24-c2-bw5-packed-prefill-finalrows-rerun.json),
[`2026-07-05-hipengine-server-ar-natural24-c4-bw5-packed-prefill-finalrows-rerun.json`](results/2026-07-05-hipengine-server-ar-natural24-c4-bw5-packed-prefill-finalrows-rerun.json),
[`2026-07-05-hipengine-server-ar-natural24-c8-bw5-packed-prefill-finalrows-rerun2.json`](results/2026-07-05-hipengine-server-ar-natural24-c8-bw5-packed-prefill-finalrows-rerun2.json),
[`2026-07-05-hipengine-server-mtp-natural24-c2-bw5-streamdraft-warm.json`](results/2026-07-05-hipengine-server-mtp-natural24-c2-bw5-streamdraft-warm.json),
[`2026-07-05-hipengine-server-mtp-natural24-c4-bw5-streamdraft-rerun2.json`](results/2026-07-05-hipengine-server-mtp-natural24-c4-bw5-streamdraft-rerun2.json), and
[`2026-07-05-hipengine-server-mtp-natural24-c8-bw5-streamverify-rerun2.json`](results/2026-07-05-hipengine-server-mtp-natural24-c8-bw5-streamverify-rerun2.json);
new retained MTP packed-prefill artifacts
[`2026-07-06-hipengine-server-mtp-natural24-c2-bw5-packed-prefill-current-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-packed-prefill-current-rerun.json),
[`2026-07-06-hipengine-server-mtp-natural24-c4-bw5-packed-prefill-current-rerun2.json`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-packed-prefill-current-rerun2.json), and
[`2026-07-06-hipengine-server-mtp-natural24-c8-bw5-packed-prefill-current-rerun2.json`](results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-packed-prefill-current-rerun2.json);
new MTP startup-warm artifacts
[`2026-07-06-hipengine-server-mtp-natural24-c2-bw5-startup-mtp-verifywarm-smoke.json`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-startup-mtp-verifywarm-smoke.json),
[`2026-07-06-hipengine-server-mtp-natural24-c2-bw5-startup-mtp-verifywarm-serial-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-startup-mtp-verifywarm-serial-rerun.json), and
[`2026-07-06-hipengine-server-mtp-natural24-c4-bw5-startup-mtp-verifywarm-serial-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-startup-mtp-verifywarm-serial-rerun.json);
new MTP route-cap validation artifacts
[`2026-07-06-hipengine-server-mtp-natural24-c2-bw5-routecap4-rerun2.json`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-routecap4-rerun2.json),
[`2026-07-06-hipengine-server-mtp-natural24-c4-bw5-routecap4-rerun2.json`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-routecap4-rerun2.json),
[`2026-07-06-hipengine-server-mtp-natural24-c8-bw5-routecap4-rerun2.json`](results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-routecap4-rerun2.json), and
[`2026-07-06-hipengine-server-ar-natural24-c8-bw5-mtpcap-sanity.json`](results/2026-07-06-hipengine-server-ar-natural24-c8-bw5-mtpcap-sanity.json);
new retained no-WMMA verifier artifacts
[`2026-07-06-hipengine-server-mtp-natural24-c2-bw5-no-wmma-verify.json`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-no-wmma-verify.json),
[`2026-07-06-hipengine-server-mtp-natural24-c4-bw5-no-wmma-verify.json`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-no-wmma-verify.json), and
[`2026-07-06-hipengine-server-mtp-natural24-c8-bw5-no-wmma-verify.json`](results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-no-wmma-verify.json);
new retained rowtile-chunk verifier artifacts
[`2026-07-06-hipengine-server-mtp-natural24-c2-bw5-rowtilechunk-verify-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-rowtilechunk-verify-rerun.json),
[`2026-07-06-hipengine-server-mtp-natural24-c4-bw5-rowtilechunk-verify-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-rowtilechunk-verify-rerun.json), and
[`2026-07-06-hipengine-server-mtp-natural24-c8-bw5-rowtilechunk-verify-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-rowtilechunk-verify-rerun.json);
new retained deferred-scatter/resetfix artifacts
[`2026-07-06-hipengine-server-mtp-natural24-c2-bw5-default-defer-scatter-resetfix-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-default-defer-scatter-resetfix-rerun.json),
[`2026-07-06-hipengine-server-mtp-natural24-c4-bw5-default-defer-scatter-resetfix-rerun2.json`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-default-defer-scatter-resetfix-rerun2.json), and
[`2026-07-06-hipengine-server-mtp-natural24-c8-bw5-default-defer-scatter-resetfix-rerun.json`](results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-default-defer-scatter-resetfix-rerun.json);
current c=1 refresh artifacts
[`2026-07-06-hipengine-server-ar-natural24-c1-bw5-current-refresh.json`](results/2026-07-06-hipengine-server-ar-natural24-c1-bw5-current-refresh.json)
and
[`2026-07-06-hipengine-server-mtp-natural24-c1-bw5-current-refresh.json`](results/2026-07-06-hipengine-server-mtp-natural24-c1-bw5-current-refresh.json);
fresh AR c>N validation artifacts
[`2026-07-06-hipengine-server-ar-natural24-c2-bw5-fresh-confirm.json`](results/2026-07-06-hipengine-server-ar-natural24-c2-bw5-fresh-confirm.json),
[`2026-07-06-hipengine-server-ar-natural24-c4-bw5-fresh-confirm.json`](results/2026-07-06-hipengine-server-ar-natural24-c4-bw5-fresh-confirm.json), and
[`2026-07-06-hipengine-server-ar-natural24-c8-bw5-fresh-confirm.json`](results/2026-07-06-hipengine-server-ar-natural24-c8-bw5-fresh-confirm.json);
instrumentation artifact
[`2026-07-05-hipengine-server-mtp-natural24-c8-bw5-packedstage-rerun.json`](results/2026-07-05-hipengine-server-mtp-natural24-c8-bw5-packedstage-rerun.json).
Prior 2026-07-03 note: llama.cpp replication lane verifier-head attribution correction:
the active
`llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-denseq8all-x8top1-f32ssm-routerrow-draftdenseq8-draftonly-directcommit`
B2 full-suite row now matches llama.cpp's normal MTP accept lifecycle and
server token-cap behavior by
committing the captured verifier row for rejected/partial blocks instead of
serial-replaying the accepted prefix, removing the old per-layer recurrent-state
D2D copy in prefill-GDN state-row capture, and using `--cycles 24
--max-output-tokens 24` so every prompt reaches the 24-token cap:
**71.52 tok/s**, **14.005 ms/output**, **1.3055× AR**, acc/output **0.596**,
draft acceptance **0.777**, target rows/output **1.171**, verifier drain
**11.436 ms/output**, replay/commit **0.044 ms/output**, **0** replay rows,
**41** discarded rows over **240** output tokens.
Versus the llama.cpp HIP B2 same-protocol diagnostic rerun cycle **14.269
ms/output**, the active compat lane is **0.264 ms/output faster** at the stage
level but still trails llama.cpp request throughput (**71.52 vs 71.91 tok/s**);
the remaining delta is target semantic/proposal economy, not verifier wall time.
Economy reconciliation shows this is not a full-request accepted/output deficit:
hipEngine is **143/240 = 0.596**, llama.cpp request rows are **136/240 =
0.567**, and the prior **0.610** llama.cpp accepted/output figure used the
stage-measured denominator **136/223**. The remaining request gap is lower draft
acceptance (**0.777 vs 0.805**) plus prompt-level variance, led by
`mixed_ja_en_translate` (**-10.21 tok/s**, one fewer accepted draft).
The `f32head` artifact filename is misleading: that retained row did not enable
`--verify-lm-head-q6-top1-dp4a`. The measured current-shape verifier-head route
does enable the flag and is rejected at **66.45 tok/s**, **15.072 ms/output**,
with unchanged acc/output **0.596**, draft acceptance **0.777**, and target
rows/output **1.171**; `target_block_lm_head_sample` rises from **1.068** to
**2.118 ms/output**.
The fixed-cycle provenance row for the same route remains **72.23 tok/s /
13.865 ms/output**. The serial-state row
remains the semantic-safe exact control at **51.85 tok/s / 19.308 ms/output**.)
Focused bonus-row target-logit diagnostics show the active semantic gap: on
`mixed_ja_en_translate` cycle 3 row 2, llama.cpp samples **668** with `668`
ahead of `8940` by **0.0096 logits**, while hipEngine bulk/serial/F32 verifier
probes all sample **8940** with `8940` ahead by **0.413-0.519 logits**.
Current exact default fastest row also uses the shared parallel attention
kernel, **AR 54.79 tok/s; best MTP B5 61.98 tok/s = 1.1312× AR**; exact cycle
wall moved **16.496 -> 16.162 ms/output** with unchanged acc/output **0.535**.
A separate natural24 token-cap c=1/c=4/c=8 diagnostic now includes llama.cpp HIP
as well as Vulkan. For hipEngine exact c=1 under the 24-token cap, the budget
sweep finds **B1 52.13 tok/s** as fastest, with **B2 52.04** and **B5 50.65**
versus AR **54.80**; B2 is faster than B5, but neither should be used as a speed
path for that token-cap protocol because B1 is fastest and all exact MTP budgets
are below AR. The opt-in GGUF server route now provides real c>N
llama-compat serving rows; current c=1/c=2/c=4/c=8 full-request MTP is
**45.38/70.53/78.76/79.61 tok/s**, above llama.cpp HIP full-request MTP
**48.22/49.69/50.56 tok/s** at c=1/c=4/c=8 except for c=1, but still behind
hipEngine AR at c=4/c=8 and llama.cpp's decode-only Vulkan aggregate scaling.
Natural24 diagnostic artifacts:
`results/2026-07-06-hipengine-server-ar-natural24-c1-bw5-current-refresh.json`,
`results/2026-07-06-hipengine-server-mtp-natural24-c1-bw5-current-refresh.json`,
`results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-default-defer-scatter-resetfix-rerun.json`,
`results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-default-defer-scatter-resetfix-rerun2.json`,
`results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-default-defer-scatter-resetfix-rerun.json`,
`results/2026-07-03-ar-mtp-default-natural24-budget-sweep-c1.json`,
`results/2026-07-03-llamacpp-hip-mtp-natural24-c1.json`,
`results/2026-07-03-llamacpp-hip-mtp-natural24-c4.json`,
`results/2026-07-03-llamacpp-hip-mtp-natural24-c8.json`,
`results/2026-07-03-llamacpp-vulkan-mtp-natural24-c1.json`,
`results/2026-07-03-llamacpp-vulkan-mtp-natural24-c4.json`, and
`results/2026-07-03-llamacpp-vulkan-mtp-natural24-c8.json`.
Refreshed natural24 cyclecap24 compat artifact (filename contains `f32head`, but
the route did not enable verifier-head top-1)
`results/2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-f32head-full.json`;
rejected current-shape verifier-head diagnostic
`results/2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-vlmheadtop1-full.json`;
economy denominator reconciliation
`results/2026-07-03-mtp-economy-denominator-reconcile.json`;
prior BF16-head natural24 cyclecap24 compat artifact
`results/2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-full.json`;
superseded 10-cycle natural24 diagnostic
`results/2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-natural24-full.json`;
fixed-cycle provenance compat artifact
`results/2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-full.json`;
new all-sync attribution artifact
`results/2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-allsync-smoke.json`;
superseded copied-state compat artifact
`results/2026-07-02-ar-mtp-llama-compat-directcommit-partial-full.json`;
semantic-safe compat control
`results/2026-07-02-ar-mtp-llama-compat-serial-state-only-partial-replay-full.json`;
direct-commit lifecycle diagnostic
`results/2026-07-02-mtp-state-lifecycle-directcommit-partial-compare.json`;
natural24 proposal comparison
`results/2026-07-02-mtp-proposal-trace-compare-natural24-mixed-ja-en-translate.json`;
serial-exact one-prompt target semantic control
`results/2026-07-02-hipengine-mtp-serialexact-natural24-mixed-ja-en-translate.json`;
bonus-row target-logit diagnostics
`results/2026-07-02-llamacpp-mtp-token-trace-b2-natural24-mixed-ja-en-translate.jsonl`,
`results/2026-07-02-mtp-target-bonus-row-hipengine-bulk-cycle3.json`,
`results/2026-07-02-mtp-target-bonus-row-hipengine-bulk-f32res-cycle3.json`,
`results/2026-07-02-mtp-target-bonus-row-hipengine-bulk-f32wide-cycle3.json`, and
`results/2026-07-02-mtp-target-bonus-row-hipengine-serialexact-cycle3.json`;
prior safe compat control
`results/2026-07-02-ar-mtp-llama-compat-directstate-prefillgdn-partialfix-full.json`;
superseded unsafe compat artifact
`results/2026-07-02-ar-mtp-llama-compat-draftdenseq8-draftonly-full.json`;
prior compat artifact
`results/2026-07-02-ar-mtp-llama-compat-parallelattn-clean-rerun-full.json`;
new exact
default artifact `results/2026-07-02-ar-mtp-default-parallelattn-full.json`;
new draft profile/compare artifacts
`results/2026-07-02-gguf-mtp-draft-rocprof-llama-compat-b2-draftdenseq8-draftonly-gpuevents.json` and
`results/2026-07-02-mtp-draft-kernel-compare-draftdenseq8-draftonly.json`;
new llama.cpp diagnostic comparison artifacts
`results/2026-07-02-llamacpp-mtp-stage-timing-b2-natural24-rerun.json` and
`results/2026-07-02-llamacpp-mtp-stage-timing-b2-natural24-rerun.jsonl`;
prior compat control
`results/2026-07-02-ar-mtp-llama-compat-parallelattn-clean-rerun-full.json`.)

The 2026-06-24 matched INT8-KV quality sweep remains retained as a diagnostic
under the blocked/rejected evidence and changelog entries, not as the live
topline.

Human-readable scoreboard for hipEngine performance. Machine-readable benchmark
attempts live under [`benchmarks/results/`](results/); this file tracks the
current fastest accepted rows, external baselines, and source-lineage targets so
humans can see what we are testing against without opening every JSON artifact.

Historical rollup changes are tracked in [`benchmarks/CHANGELOG.md`](CHANGELOG.md).

## Archived scoreboard sections (moved 2026-10-18)

The sections below the first heading were moved during the origin/main merge
so the scoreboard keeps its compactness contract while both branches' current
rows survive. Each block is the exact text the scoreboard carried.

## Superseded checkpoint ladders moved at the origin/main merge (2026-10-18)

## Qwen3.8 Flash Next K320/full-row GR-up DPP screen

A separately registered K320/full-row GR-up DPP specialization is **1.084–1.103x
faster** than the promoted DPP owner across 12 real-weight complete operations
at rows512/1024/4096, with exact gate/mixed outputs. Geometric mean speedup is
1.092x. The arm is default-off; generic DPP remains fallback. This operation
screen does not claim a model-level or default promotion.

[Protocol and artifacts](results/2026-10-06-qwen4exp-gr-k320-full-rows-screen.md).

On Radeon 8060S physical host `55ea6c509d0b49eea8de7094a1023668`, the
default-off compensated Q8_0 high/low split WMMA candidate is faster per
projection than the pipelined F32 DPP coltile parent. The operation-only
screen uses Qwen3.8-Flash-Next UD-Q4_K_XL real weights, synthetic F32
activations, five early-layer banks, and twenty counterbalanced pairs per
case at rows 512/1024/4096.

| Boundary | Parent -> candidate | Correctness scope |
| --- | --- | --- |
| Complete compensated range-safe Q8 projection, 15 cases | 1.270–2.031x; wall -21.3% to -50.8% | Independent CPU F64 sampled top-1 100%, relative L2 ≤9.93e-8; ten split GPU fixtures pass |

The complete gate compares strict chunk1024 with production plus the
compensated `dense_split_early` route at chunk4096: 12 canonical cases, 1,548
full-vocabulary rows, 128 teacher-forced transitions and three repeats. The
candidate fails the production envelope: mean KL 1.4386e-3 (limit 1e-3), p95
7.5336e-3 (5e-3), maximum 5.9744e-2 (5e-2), and top-1 98.579% (1526/1548,
limit 99%). All categories and steady transition fail at least one scope;
prefill-last and prefill-to-c1 remain near-zero. Finite outputs, registered
route engagement, state/layout metadata, deterministic repeats and teardown
pass. The failed runtime selector is removed; the diagnostic leaf remains.
This is not a model-throughput result.
No heldout, task, BF16-relative, isolation or engine-wall promotion gate was
run after the binding numerical failure.
[Protocol and artifacts](results/2026-10-05-qwen4exp-dense-split-model/README.md).

## Qwen3.8 Flash Next decode is limited by its growing non-kernel remainder

Measured on physical host `gfx1151` (`55ea6c509d0b49eea8de7094a1023668`), AMD
gfx1151, UD-Q4_K_XL, BF16 KV, production execution profile, cached build, 128
decode transitions, one process.

A decode step's device kernel sum is **46.19 ms** at a 512-token prompt and
**47.13 ms** at 4096 (**+2.0%**), while the measured decode rate falls from
21.01 to 17.40 tok/s over the same range. The device is therefore not what sets
the rate:

| Prompt tokens | Decode wall | Profiled kernel sum | Non-kernel remainder |
| ---: | ---: | ---: | ---: |
| 512 | 47.66 ms/step | 46.19 ms/step | **1.47 ms/step** |
| 4096 | 57.69 ms/step | 47.13 ms/step | **10.56 ms/step** |

The wall grows **10.04 ms/step (+21%)** where the kernel sum grows 0.94 ms/step
(+2.0%), and the remainder grows 7x with depth. The decode attention path
switches from dense full attention to QSA sparse attention plus a top-k
expansion across the same range, which raises attention cost **27%**, but
attention is only 4-5% of a decode step and MoE GEMV is 50% of it and does not
move.

Two independent checks agree that this growing remainder is host work and not
device stalls. Memoizing the per-launch build resolution removes **2.3 ms/step**
of host work and moves p512 by **+0.02%** but p4096 by **+2.53%** against a 4.0%
prediction - nothing to gain where the step has device slack, most of the
prediction where it does not. A counter-rotated same-state A/B that removes the
per-step blocking token readback changes the loop wall by **-0.87%** at p512 and
**-1.37%** at p4096, and the trailing device drain after 128 unsynchronized
steps is only **0.343 / 0.575 ms/step**, so host enqueue and device execution
are within ~1% of each other and the wall is their maximum. **A host-only or
device-only change is capped at roughly half its nominal saving.**

The ~1729 launches per step that the decode loop issues are one candidate; the
measured remainder bounds the prize at 10.56 ms/step at p4096.

A limit applies. `wall - kernel_sum` is a difference of two differently measured
quantities: the kernel sum comes from a profiled capture whose own note records
that the profiler serializes launches and inflates absolute times. Read the
46.19 / 47.13 figures as the device floor and the wall growth as the finding.
[Protocol, traces and artifacts](results/2026-10-04-qwen4exp-thermal-protocol-and-llamacpp-basis/README.md),
[host/device correction](results/2026-10-04-qwen4exp-decode-readback-split/README.md),
[probe](https://github.com/hipEngine/hipEngine/blob/qwen3.8-flash-next/scripts/qwen4exp_decode_host_bound_probe.py).

### Gemma 4 five-length BF16 comparison — diagnostic

On 2026-10-03, host `epyc`, physical GPU1 RX 7900 XTX, both engines ran
`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` with identical frozen mixed-corpus
prompt IDs, BF16 KV, greedy autoregressive decode and 128 output tokens.
Each engine has six measured samples per completed shape in two
counterbalanced order blocks, each preceded by one full-shape warmup.
Rates are medians of the six per-sample rates, in tokens per second.

| Prompt tokens | hipEngine prefill | llama.cpp prefill | hipEngine decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| 512 | 2388.9 | 3596.7 | 78.39 | 83.18 |
| 1024 | 2341.5 | 3881.4 | 83.10 | 80.30 |
| 4096 | 1435.7 | 3934.3 | 79.88 | 76.41 |
| 8192 | 1126.9 | 3995.7 | 75.63 | 75.49 |
| 16384 | shared-memory capability failure | 3510.2 | not run | 71.39 |

hipEngine uses source `ab89f293c`, plus the context-propagation harness repair
`37732bb78` for the 8192-token rows; llama.cpp uses native HIP build `8cfc315`
with `-ngl 99 -fa on -ctk bf16 -ctv bf16 -b 4096 -ub 1024 -np 1`.
Both engines use capacity 8192 for the first three shapes, 8448 for the 8192
prompt, and 16640 for the 16384 prompt. hipEngine selects prefill block 256.
Its corrected 16640-capacity probe fails before full prefill because the
sliding attention kernel requires 68672 shared-memory bytes versus 65536
available. The initial probes that silently retained capacity 8192 are
invalid for larger requested capacities and are excluded.

These are diagnostic timings, not a production numerical promotion. The
recorded BF16 continuation-profile failure is still open. hipEngine's phase
rates use the instrumented host-logits path; an untouched public device-argmax
generation separately matches its token IDs for every completed run. Decode
uses 127 subsequent forwards; llama.cpp's timed interval also includes the
first greedy sample. This is not HTTP serving throughput, cross-engine output
parity, or task-quality evidence.

Commands are `scripts/gemma4_campaign_bench.py` and
`scripts/gemma4_llamacpp_reference_bench.py`, each with `--prompt P --output
128 --samples 3 --warmup 1 --context C`, run twice in opposite engine orders.
The [comparison artifact](results/2026-10-03-gemma4-llamacpp-five-length-bf16.json)
records commands, prompt hashes, samples and ranges, source/toolchain/hardware
provenance, capacity verdicts, and public-route checks. The following campaign
rows are earlier measurements with their own protocols, not the comparator
for this table.

The 2026-09-06 `epyc`/W7900 snapshots use all ten category/heldout prompts,
greedy sampling, a 20 ms batch window and same-process true AR. All rows engage
and are token-exact on 10/10 prompts; these single runs do not qualify latency
or supply repeated-pair confidence estimates.

| Active requests / resident capacity | Requested depth | AR tok/s | MTP tok/s | MTP / AR |
| --- | --- | ---: | ---: | ---: |
| 2 / 2 | K2 | 42.20 | 42.41 | 1.005x |
| 8 / 8 | K3 | 92.67 | 97.35 | 1.051x |

A separate explicit C2/K3 qualification measured 44.69 versus 41.87 AR tok/s
(1.067x). Depths beyond K3 are not offered. [Measurements](results/2026-09-06-w7900-q4km-mtp-packet6-grid-and-c2k3.json).

**Single-request (C1) explicit MTP, legacy target route.** Three independent
runs per depth on one `epyc`/W7900 host; each run pairs every one of the ten
canonical/heldout prompts against same-process true AR with alternating arm
order, greedy, 24 generated tokens, 20 ms batch window, and a 10/10
token-exact gate against the AR output. Automatic selection stays AR.

| Requested depth | AR tok/s | MTP tok/s | MTP / AR (median, range) |
| --- | ---: | ---: | ---: |
| K0 (control, AR) | 24.42 | — | 0.9995x [0.9993, 0.9996] |
| K2 (legacy route) | 24.37 | 38.59 | 1.5844x [1.5831, 1.5862] |
| K3 (legacy route) | 24.36 | 39.70 | 1.6329x [1.6296, 1.6334] |

Source: [September 7 legacy-route measurements](results/2026-09-07-w7900-packed-c1-k0-k3-economics.json).

The K1 screening cell measured 1.3916x on the same legacy route
([1.3911, 1.3928]). These rates do not describe the packed target route
(measured below); a K7 refusal probe confirms a requested K7 runs AR
(engaged 0/10).

**Single-request (C1) packed target route — measured, not viable.** Under the
fail-closed diagnostic harness (injected one-request `packed_c1_target`
evidence row, legacy verifier forbidden process-wide, packed frontier calls
counted per run), the repaired packed target is exact but carries heavy
per-cycle overhead at one active request: three balanced pairs per depth
measured **K2 0.9908x** [0.9872, 0.9922] (a net loss against AR) and **K3
1.1140x** [1.1120, 1.1174] against the same-run K0 control 0.9986x — versus
1.5844x/1.6329x on the legacy route. The backend physical policy admits
packed C1 only at K2/K3; K1 and K4-K7 have no packed cell (a K1 harness
attempt is refused at the adapter and the legacy-forbidden guard converts
that into a hard 500; the subsequent shutdown-command timeout is teardown
noise after the aborted first request, not an idle hang). The packed
single-request route also survives K0↔MTP switching: a 40-leg sequence
(alternating explicit-MTP and automatic-K0 requests on one resident owner,
both switch directions, 130 packed frontier calls, legacy verifier never
invoked) kept every leg token-exact, engaged only the MTP legs, and exited
cleanly
([economics](results/2026-09-07-w7900-packed-route-c1-k0-k3-economics.json),
[switch proof](results/2026-09-07-w7900-packed-route-c1-k0-mtp-switch-proof.json)).
Reducing the packed one-row frontier overhead gates any packed-route
product registration. Until then the legacy route is the only
measured single-request MTP path.

Long-context verification inside that cell now keeps full-attention rows in the
staged chain across the 1,024-token split boundary instead of dropping to the
per-row scalar owner. Each row attends on the leaf the scalar owner would use at
its own position, so the batched projections, head norm/rotary, KV writes, and
output projection stay batched across rows on both sides of the boundary. On the
10-case eager long-context packet (cycle ends 1024/1025 x B1/B2/B3 plus four
controlled B3 acceptance cases, three runs per arm on this host) the packet's own
cycle wall measures **8.129 s -> 7.893 s median (-2.9%, mean -3.6%, 7 of 10 cases
faster)** at unchanged 16/32 split-K calls per case and with every correctness
flag identical against the serial-exact teacher. The same per-row leaves stay
exact at 2K, 3.6K, and 8K spans, including 32 splits per row at 8K against a
33-split workspace. The same code under the captured target graph at cycle end
1032 passes with the same 32/48/64 split-K calls. This is a verifier-route
change: the serving limits above are unchanged.
[Eager long-context verifier staged chain](results/2026-09-18-gfx1151-qwen38-long-context-eager-verifier-staged-chain.json).

**Serving status (2026-09-18):** that staged-verifier change also reached
short-context dense verifier rows, because it replaced the gate that declined the
staged route whenever the session's context limit was above the 1,024-token
split threshold. On the affected tree the automatic MTP route stopped
reproducing the autoregressive arm's greedy output: the two agreed for 8 output
tokens and diverged at token 7 for 16 or more, on an ordinary prompt, under both
the strict and the production execution profile, and the divergent text was
incoherent where the autoregressive arm's was correct. The executed route was
localized with a temporary trace of the session, layer router, and staged chain:
the commit's per-row branch launched the backend's short-context batch attention
leaf, which takes the row's position cap as a host scalar, where the plain span
leaf reads the row's own live count from the spans. The staged chain now takes
that substitution only from a caller that staged the metadata it reads back, so
the captured target graph keeps the span leaf. On the retained ladder protocol
the single-prompt arms return to exact at 8, 16, and 32 tokens, and the matched
c=1 lane returns to **23.46 tok/s against true AR's 11.74 (2.00x)**, with 99.7%
of output tokens from speculative cycles and 2.04 accepted drafts per cycle
against **9.37 against 11.75 (0.80x)** before the fix. The longer-context
verifier keeps the commit's win: the retained eager packet still moves 8.129 s ->
7.893 s with every correctness flag identical against the serial-exact teacher.
That lane's control tree is not exact in general: its two arms are byte-identical
on five of seven natural prompts and diverge at tokens 47 and 155 on the other
two, and on a raw completions prompt a 32-token run differs by one repetition
token on the control tree and on the fixed tree identically, so that residual
late divergence is a property of this verifier route that the fix restores rather
than removes and it still needs the production numerical envelope before it is
called acceptable. [Verifier AR
identity fix](results/2026-09-18-gfx1151-qwen38-mtp-verifier-ar-identity-fix.json);
[exactness regression and exact-tree
control](results/2026-09-18-gfx1151-qwen38-mtp-exactness-regression.json);
[matched serving baseline](results/2026-09-18-gfx1151-qwen38-sharegpt-natural-serving-baseline.json);
[concurrent coupling arm with an in-run AR control](results/2026-09-18-gfx1151-qwen38-mtp-serving-coupling-route-mix.json).

**Concurrency (2026-09-18):** on the fixed tree the same coupling protocol
measures **24.01 tok/s for the automatic route against 20.14 for true AR
(+19.2%) at c=2** with every speculative row at 99%+ coverage, and **12.06
against 12.14 (-0.7%) at c=4** with every speculative row at realized width 1.
The c=4 lane is AR-favorable on this model, quant, and host: a speculative cycle
there costs about 2.2 autoregressive steps (median ITL 208.4 against 141.1 ms)
while emitting about 2.1 tokens, so pairing rows cannot flip the sign, and the
retained measurement of the wider cell after the faster AR rebase is 1.0517x with
one category below 1.0. Wider realized groups therefore stay closed, and the
width-2 automatic promotion is rejected on this evidence. [Wider realized groups
rejected](results/2026-09-18-gfx1151-qwen38-mtp-wider-realized-groups-rejected.json).

**Refused groups (2026-09-18):** decomposing a due group the provider refuses
into one provider cycle per capable row is **not** a way to recover coverage. On
the protocol the review named -- a row that crosses the provider's 1023-token
window mid-stream beside a co-resident that never crosses -- the split raises MTP
output share from **1.8% to 69.3% at c=2 and 2.1% to 73.9% at c=4** while decode
falls **17.08 -> 14.17** and **18.63 -> 14.65 tok/s** end to end, and **21.33 ->
17.51** / **24.68 -> 16.94** excluding TTFT, against AR controls of 20.28 and
22.08. Acceptance is not the limit: the healthy row accepted depth 3 on all 162
of its cycles (99.8% coverage) and still cost **111.1 ms per token against 92.1
ms** when the group stayed autoregressive. A refused group therefore keeps
decoding autoregressively in one batch, and the split route stays behind a
default-off flag. The separate cost of the route itself is prefill: the refused
speculative arms spend 3.4x the AR arm's TTFT (11.9-13.0 against 3.5 s on
~840-token prompts) and then decode at the AR rate. [Refused-group split
rejected](results/2026-09-18-gfx1151-qwen38-mtp-refused-group-split-rejected.json).

**Sampled acceptance (2026-09-19):** temperature sampling is the largest
remaining reason a real request cannot use MTP at all -- every processor except an
EOS gate makes the row autoregressive, because the verifier's argmax accept emits
`argmax(p)` where the request asked for a draw from `p`. The sampled rule that
closes that gap (accept the drafted token with `min(1, p/q)`, otherwise resample
from `normalize(max(0, p - q))`) is implemented, is what the device now commits,
and **passes its arithmetic gate
on real gfx1151 rows**: across three prompts and eight decode steps each,
**824 of 824 induced-law comparisons are exact** (max total variation 4.5e-16,
max KL 9.0e-16, top-1 agreement 1.0 against a 1e-9 tolerance) over supports up to
248,320 tokens, **144 of 144** autoregressive-law agreements hold, and a
Monte-Carlo arm that drives the real accept/resample walk 4,000 times per sampler
config reports top-1 agreement 1.0 with no cell outside its calibrated limit.

Serving that route now **wins**. With the coupled accept committed on the
device, the protocol that measured **0.47x** at c=1 (**6.37 against 13.56 tok/s**,
median TTFT 5,628 against 1,735 ms) measures **26.05 against 13.73 tok/s
(1.90x)** with median ITL **36.4 against 132.1 ms** and **253 of 256** output
tokens from speculative cycles; acceptance is unchanged, so the gain is the
cycle's own cost and not draft quality. The limit was architectural: the native
target graph commits the argmax accept on device, so a sampled row used to run
without graph replay and with no device proposal, and the accept decision was
computed on the host from one full-vocabulary logits row per verified prefix
(528.5 ms per cycle against 98.9 ms for the identical draft chain at
temperature 0). A sampled row now keeps the N2 target graph through a captured
sampled accept/commit variant that walks the drafted chain with the row's own
staged draws, so the row's sampler stream stays aligned with the autoregressive
route. The production cap4 c1 evidence row advertises the sampled mode, so a
temperature request at that key is served by this route by default; c>=2 lanes
still inherit the one-row policy cell and are not covered. [Sampled-acceptance
distribution
gate](results/2026-09-18-gfx1151-qwen38-mtp-sampled-accept-distribution-gate.json);
[serving measurement
(accepted)](results/2026-09-19-gfx1151-qwen38-mtp-sampled-acceptance-serving-accepted.json);
[rejected](results/2026-09-18-gfx1151-qwen38-mtp-sampled-acceptance-serving-rejected.json).

**Historical prefix-cache hits (2026-09-18, before batched suffix prefill):**
a hit was a measured loss on a realistic
multi-turn load, and the reason is the prefill route rather than the cache. Four
ShareGPT conversations replayed as four growing turns each (272-1,098-token
prompts, 128 output tokens, the true-AR control and the MTP arm in one load)
hit **12 of 16** lookups -- every turn after the first, from
`completed_snapshot`, at 256-512 matched tokens and 158,859,264 state-clone
bytes -- and the hit rows prefill the reused-prefix suffix **one token at a
time**: **82.1 ms per executed token against 3.3 ms on the miss rows (24.9x)**, a
**33,475 ms median TTFT against 1,160 ms**, with the suffix split across 1-3
chunks in `prefill_ms`. The same refusals that block the suffix also block the
draft provider, so every hit row ran 100% autoregressive (0 cycles, one
`no_provider` event per output token) against 126 of 128 tokens from speculation
on the matching miss rows. End to end the same load decodes **3.47 tok/s with
`--prefix-cache radix` against 46.52 with it off**, so that version kept the
cache off by default. The current batched-suffix implementation and default
are described in the prefix-caching section above; these historical rates do
not describe it. MTP provider checkpoints for cache hits are still unavailable.
The earlier 11.8x prefix win was a
p256+s1 packet, where the per-token loop costs exactly one step. [Prefix hits
rejected](results/2026-09-18-gfx1151-qwen38-prefix-hit-multiturn-rejected.json);
source: [worklog entry](../worklog/entries/20260918T180419.254833Z-lhl-prefix-hit-multiturn-462873.md).

**c=1 engagement (2026-09-18):** with the server's default `auto` policy and the
production profile, Qwen3.8-27B `Q4_K_M` on gfx1151 speculates at one active
request: **20.0 tok/s against a matched 11.90 tok/s AR baseline (1.68x)** at a
517-token prompt and **17.8 against 11.75 (1.52x)** at 945, in three runs per
shape with a CV at or below 0.07% and identical generated text over the
client's first 600 characters per row; a 3,530-token prompt declines to AR at
the adapter's 1,023-token window.
This corrects the earlier public statement that production-profile requests use
AR. [c=1 engagement](results/2026-09-18-gfx1151-qwen38-mtp-c1-engagement.json).

**c=1 engagement re-verified (2026-09-19):** the same client, protocol and host
at `b25740a50`, with one `auto`-policy server load serving all three arms,
measure **20.08 tok/s for the explicit request against 11.98 for the in-load AR
control at a 517-token prompt (1.676x)** and **17.98 against 11.83 (1.521x)** at
945, with the no-field default within 0.05% of the explicit request and every CV
at or below 0.09%. A non-streaming route probe confirms engagement rather than
inferring it from the rate: the 517- and 945-token shapes report
`effective_route=speculative_mtp` with 55 and 23 cycles at 0.442 and 0.818
acceptance, while 3,530 tokens still declines inside the adapter's 1,023-token
window (selected `speculative_mtp`, effective `default`,
`decision_reason=backend_k0_fallback`). The arms' first 600 generated characters
are byte-identical on all three shapes. The topline row above is unchanged
because this run reproduces it.
[c=1 engagement recheck](results/2026-09-19-gfx1151-qwen38-mtp-c1-engagement-recheck.json).

**Realized groups and the width cells (2026-09-19):** the width policy's C5-C8
question is answered by what the server actually executes. Across 36 measured
points -- 8-prompt ShareGPT loads with four 17-34-token and four 696-841-token
prompts, at concurrency 2 through 8, with burst, 400-ms-staggered, and 50-ms
dispatch-window arrivals, each against a true-AR arm in the same load -- **every
one of the 24 speculative points ran one-row speculative groups**. No wider group
formed in any arrival pattern, so the wide cells are not a throughput lever on
real traffic and concurrency never batches speculative rows. What MTP buys at
concurrency is interleaving: with staggered arrivals it holds 6-7 of 8 rows and
about half the output tokens at every concurrency, and decodes **18.92 against
true AR's 15.22 tok/s at c=2 (+24%), 23.74 against 18.84 at c=4 (+26%), and 25.20
against 18.87 at c=8 (+34%)**, while true AR itself saturates near 19 tok/s from
c=4 up. Burst arrival is not that regime: the provider's single prompt activation
is contested, so only 1 of 8 rows engages at c=4 and c=7 and none at c=8, and
those points measure contention rather than the route.

The engaging wide cell does not survive re-measurement. On the same instrument
that qualified it (one synchronized 8-row batch per cell, 10 mtp-bench prompts,
24-token horizon, true no-MTP AR baseline in the same run) the gfx1151 production
`(8,3)` cell measures **46.88 tok/s against 50.10 AR (0.936x)** with **0 of 10
cells reproducing the AR output**, against the retained 2026-09-05 qualification
of 52.10 against 52.03 (1.0015x) with 40 of 40 cells AR-equal. The failure is not
numerical drift: every one of the 80 rows reports
`effective_route=speculative_mtp` with 7-9 draft cycles and a
`physical_streaming_category_rejected` event, because the backend's prompt-streaming
policy admits widths 1-4, so the provider opens without prompt state while the
route still runs. The generated ids agree with AR for 3-5 tokens and then land in
the same `<|im_end|>`/`<|im_start|>` loop on all 10 prompts -- the MTP arm's
output does not depend on the prompt. The cell is reachable through production
admission, not just the diagnostic resolver: the same protocol run without
`--generation2-diagnostic` engages it on all 10 cells and reproduces the identical
degenerate output. The C5-C7 refusal cost did improve to -6%/-7%/-7% from
-15%/-18%/-18%. The gfx1151 production `(8,3)` cell is therefore withdrawn: it is
removed from the backend's width/depth policy and its serving-evidence row is
deleted, so an explicit capacity-8 MTP request takes the registered strict
fallback and returns the AR output. Re-qualifying a gfx1151 wide cell requires
admitting widths 5-8 to the prompt-streaming policy first, and the current
width-8 cycle is 0.936x of AR. The gfx1100 cell is unaffected: that backend's
prompt-streaming policy admits width 8. [Width census and
C8/K3
withdrawal](results/2026-09-19-gfx1151-qwen38-mtp-width-census-and-c8-k3-withdrawal.json).

**Packed workspace lease (2026-09-19):** the eager packed-execution KV
workspace on gfx1151 now leases one slot per serving capacity instead of a fixed
eight. The slot term read a `max_batch_size` attribute the resident model runner
does not have, so every server pinned an eight-slot workspace whatever
`--max-active-requests` said. On the 27B `Q4_K_M` / BF16 KV shape with
8192-token sessions the lease falls from **256 pages (4.00 GiB) to 32 pages
(0.50 GiB) at one active request** and from 256 to **128 pages (2.00 GiB) at
four**, with device memory after a 5,469-token prompt at **33.74 -> 30.24 GiB**
and 34.55 -> 32.55 GiB. With the default automatic context the one-request lease
falls from 4096 pages (64 GiB) to **1024 pages (16 GiB)** while the resolver
spends the freed memory on context: it selects 262,144 tokens where the
8-slot lease left it 131,072, so the four-request arm leases the same 4096 pages
at twice the context. The slot term is the serving capacity and not one more:
an MTP verify group is K+1 rows *inside* one slot, and across 24 geometry
requests at one active request (two short prompts, an explicit MTP request, and
the 5,469-token prefill) the largest slot count any layout asked for was 1. No
workspace allocation failed at either capacity and every request completed.
[Workspace lease artifact](results/2026-09-19-gfx1151-qwen38-packed-workspace-lease-capacity.json);
[per-run rows](results/2026-09-19-gfx1151-qwen38-packed-workspace-lease-capacity-rows.json);
source: [worklog entry](../worklog/entries/20260918T205735.370215Z-lhl-packed-workspace-lease-capacity-be3814.md).

### Same-file prefill against every llama.cpp-family engine

The comparison above uses whatever file each lane could run. This one holds the
file fixed: unsloth Qwen3.8-Flash-Next `UD-Q4_K_XL`, twelve canonical cases,
prefill only, one warmup and three measured repetitions, same host. Every row
is an engine that can actually open that file.

| Engine | Source | KV | 512 | 1K | 4K | weighted |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| pwilkin `strix-halo` | `40a9f4d01` | f16 | 340.1 | 860.1 | **1061.8** | 859.4 |
| halo-box PR #63 head | `c4aa30229` | bf16 | 479.4 | 860.8 | 1051.6 | **915.4** |
| halo-box `strix-llama.cpp` | `5f85164` | bf16 | 467.9 | 605.7 | 704.9 | 655.3 |
| halo-box `strix-llama.cpp` | `69946438a` | bf16 | 370.7 | 621.2 | 734.4 | 654.4 |
| halo-box `strix-llama.cpp` | `69946438a` | f16 | 448.1 | 620.5 | 621.0 | 599.9 |
| upstream llama.cpp | `6011c34ce` | f16 | 320.9 | 413.9 | 460.1 | 434.1 |
| upstream llama.cpp | `6011c34ce` | bf16 | 316.4 | 419.7 | 452.9 | 429.9 |
| hipEngine at `ddfc2a746` (2026-09-15) | `ddfc2a746` | bf16 | 185.2 | 190.6 | 183.6 | 185.0 |
| **hipEngine current default** | `0ab52deea` | bf16 | 294.5 | 292.0 | 259.6 | 274.1 |
| hipEngine at `89264f901` (earlier session) | `89264f901` | bf16 | 300.3 | 297.3 | 265.7 | 279.1 |

**The current row was re-measured at `0ab52deea` after the iu8 risk multiplier was
promoted from 4.0 to 1.0.** The promotion is a same-session, worktree-controlled
A/B: against `177cb7977`, identical but for the binding, prefill moves **289.6 ->
294.5 at 512 (+1.70%), 280.6 -> 292.0 at 1K (+4.07%) and 256.1 -> 259.6 at 4K
(+1.39%)**, with decode **+0.87% / +1.73% / +0.86%**. The 1K shape gains most, so
the weighted column moves less than the 1K column suggests.
[Acceptance artifact](results/2026-10-04-qwen4exp-risk-mult-canonical-acceptance/artifact.json).

**The two hipEngine rows above are NOT a like-for-like comparison and the lower
absolute level in the current row is host drift, not a regression.** The same
protocol re-run on the pre-promotion commit in the same window reads 289.6 / 280.6
/ 256.1, which is **-3.6% / -5.6% / -3.6% below the `89264f901` row** measured
earlier in the same session on an essentially identical configuration. That drift
is larger than the promotion's 4K delta, so absolute prefill levels on this host
are not comparable across measurement windows at the 3-6% level, and the promotion
claim rests on its internally controlled A/B rather than on the row difference.

[Current baseline, per-category and reproduction](results/2026-10-04-qwen4exp-prefill-baseline-current/README.md).

Every row is total prompt tokens over total prompt time, computed by
`results/2026-09-15-flashnext-engine-comparison/comparison.py` from the raw
per-repetition timings. That module refuses a row whose case set is not the
canonical twelve, whose prompt token hashes differ from the shared reference,
whose repetition count is wrong, or whose declared measurement class is not a
rate measurement. Profiled captures are excluded by declaration rather than by
filename.

Two rows were re-measured on 2026-09-16. The `69946438a` bf16 row previously read
357.3 / 378.9 / 595.7 (weighted 511.5); its `mixed_ja_en` cases had been depressed
73-86% by a transient event that does not reproduce, and the clean re-measure is
the row shown here. The PR #63 head row is new. Both were measured without the
profiler; profiler overhead is 0.2-0.5% across the cases where the two agree, but
it is not guaranteed equal between builds, so a rate row should not come from a
profiled capture.

The 512 column is the least trustworthy: within a single case the base arm's own
repetitions drift (for example `code-p512` reads 355, 304, 302 tokens/s), so the
512 ratios carry more run-order noise than the 1K and 4K ones.

hipEngine's 4K coefficient of variation is 0.32% and its per-case medians span
183.1-184.2, so it is flat across categories. Most engines ahead of it are not
flat either, so a single-prompt number for them is not a rate.

Halo-box `69946438a` at bf16 was measured with the profiler in the capture that
also produced the kernel attribution below. That capture is diagnostic and is not
a rate row; the clean unprofiled capture is.

The measurement floor for any per-component version of that comparison is now
known, and it is not small. Three captures of the same 4K prefill - two at the
production default, one with warm PLE - hold an identical 2007-row
(role, kernel) set and attribute 100% of kernels. Between two runs of the *same*
configuration, per-(role, kernel) times at or above 20 ms move by median -0.3%
and **stdev 5.1%, range -32% to +36%**, while family aggregates move 0.5-2.1%.
The scatter grows with row size rather than shrinking, which is the opposite of
averaging noise. **So gap attribution is interpretable at the family level and
not at the individual-component level**, and a per-component "recoverable ms"
figure needs repetitions rather than a single pair of captures.
[Measurement floor](results/2026-09-16-flashnext-profile-measurement-floor/README.md).

**The gap has not been decomposed.** An earlier revision of this file split the
4K difference into a 1.65x conservative-arithmetic factor and a 3.38x
kernel-quality factor and multiplied them. That is withdrawn: telescoping two
ratios is algebra, not a causal decomposition, and equal arithmetic was never
demonstrated. The historical arithmetic-restored census is also not a
measurement of today's code with every selector restored.

What the profiles do establish is the target. A request-delimited, role-marked
capture of the current default attributes 100% of kernels by tensor role. Joined
with the GGUF tensor geometry and the expert routing config, every operation in
the prefill now has a real shape, and the 22046 ms breaks down as 14368 ms of
matmul (65.2%), 6308 ms of non-matmul (28.6%) and 1370 ms of risk/repair passes
(6.2%). The MoE block is 6599 ms (29.9%) and decomposes into gate+up 2710 ms,
down 1588 ms, repair 1370 ms and routing/scatter 931 ms. Every dense projection
- 10070 ms of the prefill - runs through one kernel family.

Those dense projections run at 2650 GFLOP/s. Quoted against this part's FP32
peak of 29696 GFLOP/s (40 CUs at 2.9 GHz) that is 8.9%, and the denominator
matters: an earlier revision of this file quoted 14.8 TFLOP/s, which is neither
this machine's FP32 rate nor its BF16 matrix-core rate. A register-resident FMA
probe reaches 96.0% of that 29696, so the denominator is honest.

**The tile space is exhausted; the kernel is not.** Every registered
coltile/rowbatch instantiation was swept on identical operands across five real
GDN layers and row counts 1 to 1024: the production instantiation is already the
fastest, and the next best is 12-14% slower. The kernel has no spills. An earlier
revision of this file added "and sits at the register-only occupancy maximum",
which is wrong for the leaf that is actually promoted: a census of the compiled
profile gives it **76 VGPR at 25 waves per CU (78.1%)**, and 32 waves would need
64. The tile conclusion is unaffected, but the occupancy claim should not be
quoted as a property of this leaf.

**Scheduling, not tiling, is where the time is.** Keeping the same tile shape
and issuing the next K iteration's Q8_0 weight-block and activation loads before
the current iteration's FMAs retire takes the exact Q8 prefill leaf from
17.322 ms to 16.137 ms on `attn_qkv` (2560 -> 10240, 1024 rows) on `gfx1151`,
**-6.84%**, with the output bit-identical on all five measured layers. That is
6.71% to 7.09% per layer and agrees with the memory-latency diagnosis above:
the arithmetic and the accumulation order are untouched, only the load issue
point moves. The promoted kernel is
`coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out`; the wave-scale parent and
the unscaled exact parent both stay registered as the rollback chain.
[Promotion, gate and artifacts](results/2026-09-29-qwen4exp-q8-coltile-pipeline/README.md).

**The wave reduction was the largest single instruction class, and it was a
`__shfl_down` tree.** Disassembling the promoted leaf gives 378 static
instructions, of which 128 are `ds_bpermute_b32` - the five reduction levels, one
LDS round trip each - plus 32 `ds_swizzle_b32` and 113 `s_waitcnt` (mostly
`lgkmcnt`), against only 55 FMA-class instructions. The tree is `4 rows x 8 cols x
5 levels = 160` shuffle ops per thread for 32 accumulators, about 40% of the
static stream. Folding the same pairs in VALU instead
(`v_permlanex16`, then `v_mov_dpp` row shifts 8/4/2, then `v_add_f32_dpp
row_shl:1`) removes every LDS access without changing the tree or the arithmetic:
**15.8936 / 15.8694 / 15.8689 / 15.8438 / 15.8465 ms against 16.1395 / 16.1421 /
16.1266 / 16.1177 / 16.1191 on five real `attn_qkv` layers, mean -1.64%, all
five winning, bit-identical with 0.0 max absolute difference**, and 378 -> 309
static instructions at identical VGPR and identical occupancy. It is promoted as
the preferred leaf behind `HIPENGINE_QWEN4_EXP_Q8_DPP_REDUCTION` (default on),
with the state gate's five hashes identical across three arms and the leaf's call
count recorded as 0 / 1072 / 0.
[DPP reduction](results/2026-10-04-qwen4exp-q8-prefill-dpp-reduction/README.md).

**The launch geometry above is not the binding cost, and that is now measured
rather than argued.** Swapping which grid axis carries the column tile keeps one
21.8 KB weight slice resident across the row sweep instead of streaming all 27.85
MB per row batch against a 32 MB MALL. It is free - identical VGPR, identical
instruction count, bit-identical output - and it is **2.1-2.9% slower on all five
layers**. If the weight re-read were the binding cost this could not lose;
sequential column-major streaming is better because it is what the hardware
prefetches. That is the third independent refutation of the traffic reading of
this family, after the GR up retile (halving a modelled 90.3% re-read costs 16%)
and the `HC-3` dead-store result (removing 4.2% of modelled traffic costs 2%).
The 6.2x gap this kernel sits inside is not closable by any locality change.

**The routed MoE block is the largest remaining prefill cost, and its repair pass is
mostly fixed cost.** The block is 40.6% of a 4K prefill, and inside it a sparse exact
repair pass costs 1370 ms - 8.6% of the whole prefill. That pass serves a Kahan-bound
criterion whose multiplier defaulted to 4.0 against a screened safe floor of 0.5-1.
Tightening it to 1.0 cuts the repaired share of rows from **0.7119% to 0.2092%,
3.40x fewer**, and passes the production numerical gate with 3.3-6.4x aggregate
margin (mean KL 3.039e-4 against 1e-3, p99 4.271e-3 against 2e-2, max 7.771e-3
against 5e-2, top-1 0.99556), including **274x better mean KL than a previously
rejected repair-free candidate on the `prefill_last` scope that rejected it**.
**It is not the production default, because the wall benefit does not transfer:**
the isolating harness reads -2.11% on `code-p4096` (17.014 -> 16.655 s, 0.2-0.3%
within-arm spread), while an interleaved A/B/A over the four 4K cases in one session
reads flat, with the 4.0 arm's clean repetitions about 0.6% above the 1.0 arms and a
0.82% same-arm drift - no between-arm effect is resolvable. **The two readings
reconcile, and that is the finding: the incidence is linear in the multiplier and the
wall is not.** 3.40x fewer flagged rows buys 2.11% where a proportional model over
the recorded 1370 ms share predicts 5.7%, because the repair kernel launches over
`risk_capacity` regardless of `risk_count`. **A mostly fixed-cost pass cannot yield
3.4x of anything, so the lever is the repair pass's launch geometry, not its
threshold.**
[Risk multiplier](results/2026-10-04-qwen4exp-q4-iu8-risk-mult-1/README.md).

The limit is therefore not the tile shape. A probe holding the projection's own
instruction mix (40 FMA and 105 integer instructions per iteration, from its
disassembly) sustains **16467 GFLOP/s, 57.7% of the measured FP32 peak**. The
projection runs at 2650 GFLOP/s, **16.1% of what its own mix can sustain**. An
earlier revision of this file inferred a 22.1% ceiling by counting issue slots
one per cycle; that model is wrong for RDNA3, which co-issues integer and FP32
work, and it understated the ceiling by more than 2x.

So there is roughly 6x of headroom that does not require changing the
arithmetic, in memory latency and scheduling rather than tiling. The byte
accounting that did not close is closed by the launch geometry. `attn_qkv` reads
and writes about 80.3 MB per 1024-row launch only if each operand is read once.
Measured from the kernel's own `gridDim` (1280, 256, 1) and its `COL_TILE=8`,
`ROW_BATCH=4` block coverage, the weight is read once per block and therefore
256 times per launch, 7.13 GB, and the activation is read once per column tile,
1280 times, 13.42 GB. That is 20.6 GB in 17.361 ms, or 1186 GB/s aggregate,
which needs L2 rather than DRAM to serve it; both operands fit inside the 32 MB
MALL (weight 27.85 MB, activation 10.49 MB). Those traffic figures are derived
from the measured launch geometry, so a memory-counter capture is still the
confirming measurement.
[Per-operation cost and the measured roofline](results/2026-09-16-flashnext-per-role-cost/README.md),
[identical-operand cross-engine replay](results/2026-09-16-cross-engine-replay/README.md).

Not a numerics result: no engine's output was compared against another's, and
hipEngine's conservative arithmetic is in place because the fast composition
failed its numerical and task gates. Not an MTP or long-context result. KV dtype
is not matched - pwilkin `40a9f4d01` asserts at load with BF16 KV - but the
effect is bounded at about 1% by re-running two engines in both dtypes. The
hyper-connection row is not comparable across engines: upstream reports no
dedicated hyper-connection kernels because that work runs through its generic
matmuls.
pwilkin `master` and halogen cannot be included: the former has no `qwen4exp`
architecture, and the latter refuses this quant family by name and publishes its
figures on `UD-IQ4_XS` instead.
[Full comparison, kernel attribution and excluded engines](results/2026-09-15-flashnext-engine-comparison/README.md).

A fourth engine family, **gufo** (a dedicated Strix Halo engine), opens the same
four shards - its own `docs/models/qwen3.8-flash-next/artifacts/model-identities.json`
records the same sha256 for all four - and is the fastest engine measured on this
file. It is deliberately **not** a row of the table above: those rows are
validated by `comparison.py` against the canonical twelve cases and their shared
prompt hashes, and gufo was measured on its own `-p` prompt sequence, so its
rates are a reference point rather than a validated row. On the prebuilt edge
binary `8ca63994...` (reports commit `98641a6`) it reaches **1168.78 / 1510.14 /
1695.37 tok/s at 512 / 1K / 4K** and **26.71 tok/s** decode at depth 0, against
hipEngine **254.31 / 251.65 / 241.53** and **19.87** measured on the canonical
twelve in the same session: **4.6x / 6.0x / 7.0x** prefill and **1.34x** decode.
gufo's own MTP path is **1.47x** its AR rate on its bench prompt and its output
sha256 is byte-identical between the two, but it **cannot load our MTP sidecar**
(`missing tensor blk.48.nextn.hc_head_norm.weight`), so no cross-engine MTP
comparison exists. The same binary also **cannot open our Qwen3.6-35B-A3B**
(`Missing required Qwen tensor: blk.0.ffn_gate.weight`) because it has no MoE
weight loader, so no same-file 35B row is possible. That hipEngine figure comes
from a different harness than the table's source and sits above the table's
published `185.2 / 190.6 / 183.6` row at `ddfc2a746`; the two protocols are not
identical (this run used a warm PLE cache and two measured repetitions), so the
table row is **not** replaced here.
[Same-file comparison](results/2026-10-04-gfx1151-gufo-vs-hipengine-same-file/README.md).

gufo's `pp` is a **full-prompt, device-synchronized prefill**, not a
cached-prefix marginal rate: `src/cli/bench/bench.cpp` times
`t0 -> ForwardPromptBatch(prompt_tokens, depth) + hipDeviceSynchronize() -> t1`
with `restore_depth()` outside the window and no reuse inside it, and the wall
clock agrees (53 s for `-p 4096 -n 0 -d 0 -r 2` against 45.30 s model load plus
3 x 2.40 s of predicted prefill). So the prefill gap is real and, at one
protocol, **5.78x**: gufo 2.40 s / 1705.94 tok/s against hipEngine 13.87 s /
295.40 tok/s at chunk 4096. The hipEngine rate is measured with `uv run`; the
raw conda interpreters resolve `hipengine` to a separate clone and are not a
valid way to measure this tree.

At **matched granularity** - one 4096-row pass, both sides traced - the gap is
**5.77x and uniform across every bucket**: dense projections 6.93x (43.6% of
hipEngine's prefill time), routed MoE 5.59x (31.7%), attention/GDN/router/other
4.61x. So no single kernel family is the answer, and it is **not launch count or
scheduling** - gufo issues 4,237 launches per prefill against hipEngine's 2,766,
1.53x more. The difference is per-kernel throughput.

The 27B `Q4_K_M` row is **not a dense control**: that file declares architecture
`qwen35` (65 dense layers) while Flash-Next declares `qwen4exp`, so those two
engines are running different model implementations. The table shows the
*qwen35* path is at parity with gufo; it does not show the qwen4exp dense
projections are fast, and the trace shows they are not.
[Gap verification](results/2026-10-04-qwen4exp-gufo-prefill-gap-verified/README.md).

### Long context 8K-256K on the same file

The comparison above stops at 4K. Extended to 262,008 tokens on the same host, the
same file and the same protocol, against two llama.cpp-family builds. Decode is
the median step over each rung's four categories; prefill is their mean.

| Prompt tokens | hipEngine prefill | upstream prefill | pwilkin prefill | hipEngine step | upstream step | pwilkin step |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 262.0 | 462.0 | 982.7 | **51.6 ms** | 56.1 ms | 47.5 ms |
| 32,768 | 239.8 | 381.0 | 991.3 | **52.4 ms** | 73.7 ms | 50.7 ms |
| 131,072 | 183.8 | 233.9 | 894.4 | 345.3 ms | 160.3 ms | 52.2 ms |
| 262,008 | 149.7 | - | - | 346.5 ms | - | - |

262,008 tokens is the largest prompt this harness can serve inside the model's
native 262,144 context, since it sizes the allocation at prompt plus the decode
window. pwilkin `40a9f4d01` runs f16 KV (that fork asserts F16 in its `qwen4exp`
graph and aborts on bf16, as recorded above); upstream `6011c34ce` runs bf16.

**Prefill is the clean column, and the gap has two different sizes.** Ours falls
42.5% from 8K to 262,008 (260.5 -> 149.7 tok/s for the `code` case, the one
category present at every rung); upstream's falls 49.4% (462.0 -> 233.9) and
pwilkin's is flat (982.7 -> 894.4, -9.0%). So we are **1.8x behind upstream at 8K
narrowing to 1.3x at 128K, and 3.8x behind pwilkin widening to 4.9x**. The
flatness is the property to copy.

**The decode column is not a depth curve.** Its two values inside the 8,192 rung
(13.53 and 6.79 tok/s) are the same case family minutes apart at the same prompt
size, and they differ by the ratio between this host's boost and base CPU clocks.
Held still with a 30 s settle before the decode window, the step is flat: 51.6 ms
at 8,192 and 52.4 ms at 32,768, +1.5% for four times the context, with the host's
maximum core at 4.9-5.0 GHz and the GPU 79% busy. At 65,536 a 30 s settle cannot
restore boost after a 310 s prefill, the maximum core reads its 2,000 MHz base
clock in all 512 in-window samples, and the step is 170.9 ms. Across the whole
ladder the requested clock reads exactly 2,000 MHz in all 291 samples that cover
the four largest rungs, and a fixed CPU workload that takes 116-118 ms between
runs takes 730-762 ms during a comparator rung and 5,800-7,400 ms during the
256K rung.

**In the settled state our decode sits between the two builds** - 1.09x faster
than upstream and 1.09x / 1.04x slower than pwilkin at 8K and 32K. The contrast
that makes the attribution concrete is that a depth curve *is* measurable in this
family: upstream's step grows 56.1 -> 73.7 -> 160.3 ms from 8K to 128K (+186%)
while pwilkin's grows 10% and our settled step grows 1.5% from 8K to 32K. Our
continuous ladder's 4.7x from 8K to 64K is host state, not depth.

What remains ours to fix is the step's dispatch path: 353-545 kernel launches,
958 JIT build-cache-key resolutions, 375 file opens and 209,933 Python calls per
decode step, with identical per-step call counts at 1,024 and 65,536 tokens while
each call costs 9-14x more on the clamped host.
[Long-context ladder, both host instruments and all rungs](results/2026-10-02-qwen4exp-long-context-ladder/README.md).

### Identical-operand cross-engine replay

Per-component attribution compares two engines' own traces. This protocol
compares the two engines on the same bytes. One projection is captured from a
real prefill - the resolved dispatch key, the raw weight with a sha256 identity,
the activation matrix in the dtype the kernel was handed, and the output - and
then both hipEngine's recorded kernel and the pinned comparator's MMB entry point
run on that packet. Neither adapter can report a fallback: the hipEngine side
requires an exact-key registration, and the comparator side requires
`ggml_cuda_mmb_supported_mm` to select MMB and errors rather than timing when it
does not. Numerical differences are reported against four float64 references so
the rounding sources separate.

First result, `layers.8.attn_qkv`, rows=1024, K=2560, M=10240, 53.69 GFLOP, on
`gfx1151`:

| Engine | Kernel | Complete ms | TFLOP/s | Conversion ms |
| --- | --- | ---: | ---: | ---: |
| hipEngine production | `coltile8_rowbatch4_wave_scale_f32_f32_out` | 17.361 | 3.09 | fused |
| hipEngine strict | `coltile8_rowbatch4_f32_f32_out` | 19.716 | 2.72 | fused |
| comparator | `mmb_dense_kernel<128, 256, 64, 64, 1>` | **1.492** | **35.99** | 0.149 |

The production row is the leaf as it stood in this replay packet. The leaf is
now the pipelined sibling of the same tile shape at **16.137 ms** on the same
operation, a further 6.84% below the number in this table; see the scheduling
result above.

hipEngine takes 11.70x the comparator's time on this operation. Its replay
reproduces the captured output bit-exactly, and hipEngine tracks the exact
float64 reference (mean absolute difference 4.33e-08) while the comparator tracks
the both-bf16 reference (2.17e-06), so the remaining difference is bf16 rounding
rather than a defect. The mechanism is the row reuse stated above: 4 rows per
block against 256, with 512 bytes of LDS against 55,296.

The operation runs 144 times in a 4096-token prefill, so this one geometry is
2500 ms of the prefill, 11.2% of the most recent published 4K rate. That share
is a bound, not a measured end-to-end delta: the per-call time and call count
come from one capture, the prefill total from a different commit.
[Cross-engine replay](results/2026-09-16-cross-engine-replay/README.md).

A wide-row Q8_0 kernel ported from the comparator's own MMB tile closes most of
that gap on the same packet: `dense_wide256_f32_f32_out` runs **2.570 ms**
against the production dispatch's **17.319 ms** (`coltile8_rowbatch4_wave_scale`),
**6.74x**, and 1.72x the comparator's complete-operation 1.492 ms; against the
strict dispatch's 19.663 ms it is 7.65x. The two matmul kernels now use
identical resources and launch geometry (256 VGPRs, 55,296 bytes of LDS, grid
20480x4) and differ by 1.93x; a timing-only probe of the same kernel reading a
pre-converted f16 activation runs **1.303 ms**, at the comparator's 1.339 ms
kernel time, which attributes the remainder to the activation representation
rather than the kernel. When that packet was written the route was registered but
not a default: f16 operands put it at 2.83e-03 against the exact float64
reference, the same arithmetic class the registered `wmma_prefill` family already
has, and no production gate had been run.
[Wide-row Q8_0 prefill candidate](results/2026-09-16-dense-wide-q8-prefill-candidate/README.md).

**That gate has since been run, and the route is the production default for layers
16-47.** The certified plan for `gguf_ud_q4_k_xl` binds
`HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE=1` with
`HIPENGINE_QWEN4_EXP_Q8_DENSE_WIDE_LAYERS` at 16-47, so the wide kernel replaces
the coltile chain on two thirds of this model's Q8 projections and the exact
coltile chain keeps every layer below 16 as the registered strict fallback. The
same plan clears `HIPENGINE_QWEN4_EXP_Q8_WMMA_LAYERS`, because both families
selectable for the same layers is the contention the 2026-09-17 route fix had to
resolve. **The consequence for how this file's per-operation table should be
read:** the dense-projection rows below are a 2026-09-16 capture taken before
that certification, so they price the exact chain on all 48 layers and are an
upper bound on the current prefill rather than a description of it.

### Raw IQ dense prefill (gfx1151)

The published UD files reached none of hipEngine's optimized kernels: a
model-wide veto stripped the repacked layouts from every rank-2 tensor whenever
any raw-IQ tensor was present, so 0% of their weight bytes were in a layout the
optimized families can consume, against 94.8% for the plain `Q4_K_S` file of the
same model. Making that veto per-tensor, widening the dense T16 role coverage,
and routing raw IQ prefill through the integer-MMQ kernel took `UD-Q4_K_M`
prefill from 22.1 to 150.3 tok/s on the published sweep protocol (512/128,
zbook / Radeon 8060S), choosing the route that is admissible under the
production envelope over a faster one that is not.

| Stage | Optimized weight bytes | Prefill | Decode |
| --- | ---: | ---: | ---: |
| Start | 0.0% | 22.1 tok/s | 6.21 tok/s |
| Per-tensor repack eligibility | 44.2% | 29.9 | 7.24 |
| Dense T16 role coverage | 61.3% | 41.5 | 7.62 |
| Dense IQ integer MMQ | 61.3% | 127.2 | 7.63 |
| Four-quant integer MMQ | 61.3% | 171.9 | 7.71 |
| Four-quant W4A16 (current) | 61.3% | **150.3** | 7.69 |

The same host and protocol run the plain `Qwen3.8-27B-Q4_K_S` file at 294.8
tok/s, so the gap between the two files narrowed from 13.3x to 1.96x.

**Accuracy is ranked against hipEngine strict, not against an external engine.**
`docs/EXECUTION-PROFILES.md` section 6 defines the production gate as strict
versus candidate production on the same artifact, and section 7.1 is explicit
that another engine is a comparison oracle rather than the definition of strict
bytes. Scored that way, over 162 teacher-forced rows:

| Route | Mean | p95 | p99 | Max | Rows over the 5e-2 ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-quant MMQ | 0.001038 | 0.003479 | 0.014385 | 0.049730 | 0 |
| Four-quant MMQ (current) | 0.002110 | 0.006797 | 0.024044 | **0.170390** | **1** |
| Four-quant W4A16 | **0.000827** | 0.004547 | 0.012475 | **0.023513** | 0 |

The integer-MMQ route **exceeds the binding 5e-2 absolute maximum-row ceiling
at one position**, so it is not admissible under that envelope. **W4A16 is
therefore the default**, passing every threshold at a 12% throughput cost; the
integer route stays registered. See
[`gate reference`](results/2026-09-09-zbook-ud-production-gate-reference.json).

Every rate here is gross, from a power- and thermal-limited laptop whose
plain-file result is 294.8 tok/s against a published 396.1 for the same
model/quant on a desktop part. Treat the absolute numbers as provisional
pending that re-measure; the ratios and the accuracy ranking are same-host.

The older raw-IQ2_XS residency experiment is recorded in
[benchmark history](HISTORY.md#ud-raw-iq2-xs-residency-diagnostic).

#### Full-depth 256Ki endpoint (2026-10-09)

On **zbook / Radeon 8060S (gfx1151)**, both engines ran the same
`UD-Q4_K_XL` artifact with BF16 K/V, greedy decoding and 128 output tokens
at 262,015 prompt tokens + 128 outputs = 262,143 of the 262,144-token
context (llama.cpp marks the exact boundary truncated). Both engines
received the same prompt IDs (`ca711237…f276144`, sha256-identical to the
2026-10-06 endpoint, so the comparator rows pair directly).

| Prompt tokens | hipEngine prefill | llama.cpp prefill | hip/llama | hipEngine decode | llama.cpp decode | hip/llama |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 262,015 | **328.8 tok/s** | 227.9 tok/s | **1.44x** | **10.21 tok/s** | 7.21 tok/s | **1.42x** |

hipEngine leads both phases at the full context: the promoted route (WMMA
prefill, Q8_0-K/Q4_K-K T16 four-wave, Q5_1 T16 expert down tiles, the
router full-block SGEMM tier, and the staged PV singleton decode window at
32 keys) measures 328.8 tok/s prefill and 10.21 tok/s decode. The hip side
ran the full prefill once and decoded from the saved cross-process KV
state on the same tree; the restored decode's 128 greedy IDs equal the
mint-time decode exactly. llama.cpp rows are the 2026-10-06 endpoint's
unchanged (pinned `17252c769`, full uncached prefill, repeatable IDs).
The 2026-10-06 endpoint on the pre-campaign route measured 57.15 / 5.51
tok/s (0.25x / 0.76x), so this campaign's promoted path moved the full
context from trailing on both phases to leading both.

[Artifact](results/2026-10-09-gemma4-gfx1151-256ki-paired.json).
[2026-10-06 endpoint, prior route](results/2026-10-06-gemma4-gfx1151-256ki-paired.json).

#### Full-depth 256Ki endpoint (2026-10-06)

On **zbook / Radeon 8060S (gfx1151)**, both engines ran the same
`UD-Q4_K_XL` artifact with BF16 K/V, one uncached prompt, greedy decoding and
128 output tokens. The valid endpoint uses **262,015 prompt tokens + 128 outputs
= 262,143 of the 262,144-token context**, because llama.cpp marks a request
truncated when the final generated token exactly reaches the context boundary.
Both engines received the same prompt IDs (`ca711237…f276144`); each had one
full-shape warmup and two measured requests.

| Prompt tokens | hipEngine prefill | llama.cpp prefill | hip/llama | hipEngine decode | llama.cpp decode | hip/llama |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 262,015 | 57.15 tok/s | **227.86 tok/s** | 0.251x | 5.51 tok/s | **7.21 tok/s** | 0.764x |

At this depth, llama.cpp is **3.99x faster in prefill** and **1.31x faster in
decode**. hipEngine's production route completed the full prompt with finite
logits, repeated instrumented IDs, and public-path parity; llama.cpp completed
full uncached prefill with repeatable output IDs and graph reuse. The 262,016 +
128 exact-boundary attempt is excluded because llama.cpp reported `truncated`.
The capacity rehearsal measured a 113.05 GiB tracked peak, while this endpoint
is the full-depth execution result. This is a two-sample endpoint, not a full
variance study or an HTTP serving-throughput claim.

[Commands, prompt identity, source revisions and correctness checks](results/2026-10-06-gemma4-gfx1151-256ki-paired.json).

#### Paired-head score reuse (2026-10-05)

On **zbook / Radeon 8060S (gfx1151)**, the production staged-attention path
shares each K-vector load across two query heads of the same KV head. A
same-process public-generation A/B uses identical prompts and weights, BF16
KV, context 33024, one greedy output token, one warmup per arm/shape and two
samples per arm in alternating order. The table reports synchronized request
wall time, including prefill and first-token sampling, not decode throughput.

| Prompt tokens | Original score path | Paired-head reuse | Wall reduction |
| ---: | ---: | ---: | ---: |
| 512 | 0.4635 s | 0.4540 s | 2.05% |
| 8192 | 14.5560 s | 13.6907 s | 5.94% |
| 32768 | 114.1847 s | 104.5852 s | 8.41% |

The change is on the default path. All compared output IDs match; 249 scoped
CPU/GPU checks include BF16/F32 parent parity, independent long-key oracle,
mask/window edges and workspace ownership. A separate eight-output public
request confirms the unmodified default route. The 32K baseline samples vary
from 110.84 to 117.53 s; two samples do not establish a general performance
bound. No new 128K/256K, decode-rate, gfx1100 or llama.cpp result is claimed.
[Commands, samples, library hashes and correctness checks](results/2026-10-05-gemma4-gfx1151-staged-score-reuse.json).

#### End-to-end comparison checkpoint (2026-10-03)

On zbook/Radeon 8060S, hipEngine and llama.cpp HIP receive identical prompt
IDs, BF16 KV, greedy 128-output requests ignoring EOS, and equal observed
context capacities rounded to 256 tokens above prompt+128. Each row is the
median of three requests after one full-shape warmup. Decode measures 127
single-token forwards following the actual full prompt; llama.cpp's time
also includes the first greedy sample. Loading is outside both phase scopes.

| Prompt tokens | hipEngine prefill tok/s | llama.cpp prefill tok/s | hipEngine decode tok/s | llama.cpp decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1051.9 | 902.6 | 27.26 | 36.29 |
| 1024 | 888.2 | 1175.4 | 29.46 | 33.78 |
| 2048 | 739.1 | 1151.7 | 29.28 | 30.47 |
| 4096 | 641.6 | 1135.6 | 28.25 | 29.34 |

All four rows process the entire uncached prompt, preserve repeat IDs within
each engine, and match IDs across engines and hipEngine's public route.
Instrumented hipEngine logits are finite. The 8192-token reference is an
output-drift diagnostic, not an accepted row: identical requests produce two
different continuations starting at generated index three. hipEngine does not
lead both metrics at these four depths. No full-depth 16K–256K measurement of
this default is established by the fixed-context replay results below.
[Protocol, samples, identities and rejected 8K outputs](results/2026-10-03-gemma4-gfx1151-depth-checkpoint.json).

#### Rebase integration check (2026-10-03)

On zbook/Radeon 8060S, the integrated production path and the pre-rebase
checkout use Gemma `UD-Q4_K_XL`, BF16 KV, equal context capacities,
128 greedy outputs ignoring EOS, and identical uncached prompt IDs.
Three measured requests follow one full-shape warmup per checkout.
These phase timings are not HTTP throughput or a llama.cpp comparison.

| Prompt tokens | Pre-rebase prefill s | Integrated prefill s | Latency change |
| ---: | ---: | ---: | ---: |
| 512 | 0.4956 | 0.4976 | +0.39% |
| 2053 | 2.8351 | 2.7353 | −3.52% |
| 8192 | 15.1967 | 14.7111 | −3.19% |
| 16384 | 40.1761 | 38.1657 | −5.00% |

All four public/instrumented output checks pass, and each integrated run
matches the pre-rebase 128 output IDs. Without host rotary-table reuse, a
seven-sample 512-token confirmation measures **0.4873 → 0.4990 s (+2.39%)**.
This records the integration before the host-table change below, not an overall
non-regression finding or a replacement model topline. Kernel parent/CPU-reference
and stream/sentinel tests pass; the fresh unit tier has only two inherited
VibeVoice failures. Saved measurements predate a repaired variant-manifest
label; the artifact separates actual traced execution from that stale label.
[Commands, samples, provenance and limitations](results/2026-10-03-gemma4-gfx1151-rebase-fused-t16.json).

#### Host rotary-table reuse (2026-10-03)

On zbook/Radeon 8060S, Gemma `UD-Q4_K_XL`, production/BF16 KV, single-request
128-output greedy generation uses identical natural prompt IDs and context
capacities in the pre-rebase and integrated checkouts. Seven measured requests
follow one full-shape warmup, except the 2053-token baseline has three samples.
These are runner phase timings, not HTTP throughput or a llama.cpp comparison.

| Prompt tokens | Pre-rebase prefill s | Integrated prefill s | Latency change |
| ---: | ---: | ---: | ---: |
| 512 | 0.4906 | 0.4645 | −5.31% |
| 1024 | 1.1551 | 1.0639 | −7.89% |
| 2053 | 2.8351 | 2.7151 | −4.23% |
| 4096 | 6.3909 | 6.1011 | −4.53% |

The default runner reuses one host rotary-table range per configuration across
reset and decode. At 512/1024, these warm requests reuse the tables; at
2053/4096, chunking replaces ranges and still computes the original tables.
First or changed ranges also compute the original tables: **no cold-miss speed
improvement is claimed**. Every block still uploads fresh tables; no prompt
activations, logits, KV or device weights are cached by this optimization.

All warmup, sample and public output IDs equal their pre-rebase references.
Public 512→512→257→257→512 requests show miss/hit/miss/hit/miss. Full logits
at cache miss/hit are byte-identical after intervening decode, and graph replay
parity passes. Host tables occupy 3 MiB at 512; close releases their entries.
[Commands, samples, provenance and correctness checks](results/2026-10-03-gemma4-gfx1151-rope-prefill-cache.json).

#### Shared transient attention workspace (2026-10-03)

On zbook/Radeon 8060S, Gemma 4 26B-A4B `UD-Q4_K_XL` with BF16 KV and
8,192 prompt tokens / 128 greedy outputs uses one attention workspace owner
across its 30 serial layers. An instrumented public `LLM.generate_detailed()`
control measures 522,125,312 retained workspace bytes (0.486 GiB), compared
with 5,558,108,160 bytes (5.176 GiB) using separate per-layer owners. All 128
full-logit rows are finite and bit-identical between the controls; generated
IDs also match. This is an allocation/ownership result, not a latency or
full-depth capacity result. Standalone layers keep independent owners.
[Driver, allocator counts and full-logit hashes](results/2026-10-03-gemma4-gfx1151-shared-workspace.json).

#### Singleton staged-attention PV (2026-10-03)

On physical host **zbook / Radeon 8060S (gfx1151)**, the default production
staged-attention path uses independent output-dimension slices for a single
query token, preserving each output's ascending-key FP32 accumulation chain.
Synthetic BF16 attention with 16 query heads measures **28.7–81.7% lower latency**
across ten sliding/full geometries at 127/513/2053/8191/17000 keys. Three
seven-pair AB/BA blocks use identical device buffers and reusable workspace;
all independent outputs are finite and bit-identical. Eight multi-query controls
meet the predeclared candidate/baseline pooled-median limit of 1.02.

A same-residency model diagnostic uses `UD-Q4_K_XL`, BF16 KV, capacity 8207,
a fixed teacher token and prefix, and nine alternating replays per arm after
warmup. Both arms bind frozen libraries identically; times include forward,
host argmax and synchronization, not prefill or request loading:

| Teacher-prefix tokens | Baseline decode wall | Singleton decode wall | Latency reduction |
| --- | ---: | ---: | ---: |
| 513 | 38.25 ms | 36.89 ms | 3.5% |
| 2053 | 48.05 ms | 38.01 ms | 20.9% |
| 8191 | 64.84 ms | 37.97 ms | 41.4% |

Every replay's full logits match baseline bits. A separate `LLM.generate()`
request at 2053/4 selects staged attention; cached native profiling confirms
32-thread singleton PV kernels. The 134 unit/GPU primitive checks pass, and
two saved 64-row strict teacher chains match full logits bit-for-bit. These
measurements do not establish a free-running throughput curve, a 256K result,
a llama.cpp comparison, or total host overhead.
[Commands, samples, attribution and checks](results/2026-10-03-gemma4-gfx1151-staged-pv-singleton.json).

#### Staged-attention PV specialization (2026-10-03)

Production uses strict-order staged attention. Specializing the resident GQA
query rows removes dynamic row checks from its weighted-sum stage without
changing arithmetic, allocation, or the three-stage launch sequence. On physical
host **zbook / Radeon 8060S (gfx1151)**, synthetic BF16 causal blocks measure:

| Query rows / keys | Head dim / KV heads / window | Baseline ms | Specialized ms | Latency reduction |
| --- | --- | ---: | ---: | ---: |
| 512 / 513 | 256 / 8 / 1024 | 3.667 | 2.722 | 25.8% |
| 512 / 513 | 512 / 2 / 0 | 5.158 | 3.947 | 23.5% |
| 512 / 2053 | 256 / 8 / 1024 | 16.242 | 13.266 | 18.3% |
| 512 / 2053 | 512 / 2 / 0 | 26.403 | 22.686 | 14.1% |
| 512 / 8191 | 256 / 8 / 1024 | 16.155 | 13.424 | 16.9% |
| 512 / 8191 | 512 / 2 / 0 | 112.772 | 100.557 | 10.8% |
| 127 / 17000 | 256 / 8 / 1024 | 3.931 | 3.032 | 22.9% |
| 127 / 17000 | 512 / 2 / 0 | 61.799 | 54.468 | 11.9% |

Each row has 16 query heads. Values are pooled medians from three seven-pair
AB/BA blocks, timed with default-stream HIP events on shared buffers and reusable
workspace, with two configured warmups plus untimed setup/capture launches per
arm. The baseline is the prior staged library,
not WMMA attention. Independent captures poison output and workspace with NaNs;
all outputs are finite and bit-identical. These are synthetic kernel-subwindow
measurements, not model throughput or a context-scaling curve.

A same-residency, fixed-one-output-token runner diagnostic measures prefill at
513/2053/8191 tokens as **0.542 → 0.524 s**, **3.072 → 2.844 s** and
**16.573 → 15.232 s** (3.3/7.4/8.1% lower latency), three paired samples per
arm after a full-shape warmup. Both arms use frozen-library bindings and produce
the same IDs. A separate unmodified `LLM.generate()` request at 1537/4 confirms
staged selection; a public profiler names the specialized two-/eight-row PV
kernels. The 100 primitive checks pass, and two saved 64-row strict teacher
chains match full logits bit-for-bit. No new decode, model-topline, llama.cpp
comparison or 256K performance result is claimed.
[Commands, samples and checks](results/2026-10-03-gemma4-gfx1151-staged-pv-resident-rows.json).

#### Model-throughput measurement (2026-09-29)

The following model-throughput row was measured before the 2026-10-03 staged-PV
specialization; it is not a measurement of that change.

Dense T16 Q8 WMMA prefill recomputes non-finite accumulator elements in FP32
from the original activation, so oversized GeGLU inputs do not require disabling
the dense down-projection fast path. A same-residency 512–4096 prompt diagnostic
with eight output tokens measured median prefill changes of -0.46% to +0.75%
against the pre-repair WMMA library, with identical generated tokens and uncapped
logits at the checked teacher positions. This is a correctness-repair check,
not a replacement for the 512/128 topline below. See the
[range-repair diagnostic](results/2026-09-29-gemma4-dense-range-repair.json).

Prefill runs the routed experts through int8 MMQ routes. The fused gate/up
projection and the down projection each pack the block's activations to Q8_1
blocks and contract them with `dp4a`, reading an expert's weight row once per
pass and reusing it across that expert's rows. Every layer takes both routes:
they match the model's mixed quantization against the shapes they declare — 29
layers of `Q4_K` gate/up with `Q5_1` down, and layer 29 of `Q5_K` with `Q8_0` —
so the layer whose quantization differs from its siblings is routed by the same
rule as the rest rather than falling to a slower fallback.

| Workload | Prefill | Decode | Public wall |
| --- | ---: | ---: | ---: |
| 512/128 | **1242 tok/s** | 28.92 tok/s | **4.38 s** |

Both arms of that row were measured in one session with only the Q4_K gate/up
leaf's source file, its wrapper, its route and its loader repack differing:
**1147 to 1242 tok/s prefill, 28.374 to 28.924 tok/s decode, 4.86 to 4.38 s
public wall**, path parity true in both. The leaf itself goes **4.087 to 2.987 ms
per call at 512 tokens and 4.170 to 3.0723 at 4096**, 29 and 232 calls
respectively, and the output is bit-identical.

The leaf reads its weight tile through LDS now. The tile is repacked K-major, a
pure permutation that puts the byte for (byte column `p`, K value `k`) at
`p * 16 + (k % 16)` inside its 128-byte K tile, so the sixteen K values one lane
needs for its byte column become one contiguous 16-byte block. Each sub-block's
512 staged bytes are copied by one coalesced 128-bit load per lane and read back
as one 128-bit LDS load per weight fragment, replacing sixteen scalar global byte
loads. Reading the same fragment straight from global memory instead is **1.98x
slower**: one load per fragment leaves the compiler nothing to batch, so it keeps
more fragments in flight to hide L2 latency and asks for 256 VGPRs -- the ISA
maximum -- with 202 spilled instructions, against the row-major decode's 175
VGPRs and no spill. The LDS read is short-latency enough not to need batching,
and the budget lands at **172 VGPRs with no spill and 99.2 instructions per
WMMA** against the row-major decode's 124.4.

An earlier published row for this workload was 121.90 tok/s prefill, 21.14
tok/s decode and a 10.240 s wall. The intervening work was the int8 MMQ expert
routes becoming the default, the Q5_1 down projection's inner-loop memory
traffic, layer 29 reaching its siblings' routes, prefill attention no longer
walking the columns its own causal mask zeroes, the Q4_K gate/up leaf's
per-(sub-block, k-tile, half) bookkeeping moving out of its K loop, and now that
leaf reading its tile through LDS. Prefill-only
kernel time at 512 tokens divides into the routed experts at 46.8%, the dense
projections and lm head at 26.9%, and attention at 19.2%. At 2048 tokens
attention is 46.2% and the expert block 31.1%, so attention is the only term
that grows with prompt length and past the sliding window it becomes the largest
single one.

The projection kernels are fetch-bound, not weight-bound: with the weight reuse
in place the two expert projections were still 68% of prefill kernel time while
moving only ~4 GB/s of weight bytes, and isolating the shipped kernel's parts put
30 ms of 49 ms in the Q4_K dequant and 21 ms in the activation-side multiply.
Staging the expert's activation rows in shared memory and hoisting each column's
`d*scale` / `dmin*min` pairs into shared memory per 32-element sub-block is an
exact rewrite of the same expressions, so it is **2.07x** on that kernel with 0
of 5,767,168 bf16 outputs differing. The T16 gate/up WMMA leaf is a different
route to the same projection, and it gains **1.294x** on its own fixture and
**1.200x** in situ by hoisting its per-(sub-block, k-tile, half) bookkeeping out
of the K loop and dropping a column-validity predicate that no stored column
could observe. That is also bit-identical, 0 of 5,767,168 outputs differing, and
it is what the +7.0% row above measures.

Routing the `Q4_K` gate/up through the row-batched WMMA prefill instead exceeds
the production `kl_max` limit at 0.167959 on 2 of 1023 teacher-forced rows (both
rows keep their top-1 token; the divergence is a compressed tail), so it is not
shipped. Evidence:
[public-path row](results/2026-09-28-gemma4-q5-1-down-mmq-load-width-accepted.json);
[prefill census](results/2026-09-28-gemma4-gfx1151-prefill-census-layer29-closed.json);
[`Q5_1` down reuse](results/2026-09-27-gemma4-moe-prefill-grouped-accepted.json);
[`Q4_K` gate/up reuse](results/2026-09-27-gemma4-moe-prefill-q4k-grouped-accepted.json);
[`Q4_K` staged fetch](results/2026-09-27-gemma4-moe-prefill-q4k-staged-accepted.json);
[`Q4_K` gate/up T16 leaf](results/2026-09-29-gemma4-t16-gate-up-leaf-invariant-hoist.json);
[`WMMA row-slice rejection`](results/2026-09-27-gemma4-moe-prefill-wmma-rowslice-rejected.json).


These screens were superseded and moved out of the operational scoreboard, which
has to stay under its 150 KB compactness contract.

## Qwen4Exp MT-8 rollback/replay accounting diagnostic

A CPU-only instrumented screen covers a four-token Qwen4Exp MTP proposal at all
rejection depths, all-reject and full-accept. Target verification stops at the
first mismatch, while the draft executes the proposal and trims its cursor.
Target forwards are 1/2/3/4/4; draft forwards are 4 in every case. Restored
bytes, restore allocations and per-cycle allocations are zero. The shared
resident-weight attachment is counted once, not once per rollback case. No
production default or performance claim changed.

[Protocol, test and artifact](results/2026-10-07-qwen4exp-mt8-rollback-replay-accounting/README.md).

## Qwen3.8 Flash Next dense Q8 checked/full-row complete-engine diagnostic

On the Radeon 8060S/gfx1151 host, the checked-int32/full-four-row dense Q8 DPP
sibling was run through the complete Qwen4Exp request path over all 12 canonical
cases. The candidate remains diagnostic-only and the parent remains the default
fallback.

| Metric | Parent | Checked sibling | Ratio |
| --- | ---: | ---: | ---: |
| Prefill | 322.442 tok/s | 336.954 tok/s | **1.0450x** |
| Decode | 16.211 tok/s | 16.409 tok/s | **1.0122x** |
| Aggregate client wall | 493.845 s | 481.402 s | **0.9748x** |

The one-residency run used 72 measured arms and engaged the candidate 3,564 times.
All 12 trajectories were exact and deterministic, with zero active allocations
at teardown. A cached one-case kernel trace observed 396 positive-duration
candidate launches and 476 parent launches with the expected checked/parent
signatures, workgroup 128, grid `5120x128` and scratch 0. This is complete-engine
diagnostic evidence, not a promoted model-rate row or GUFO comparison.
[Protocol, artifact and trace identity](results/2026-10-07-qwen4exp-dense-dpp-checked-full-rows-engine-ab/README.md).


On Radeon 8060S/gfx1151 host `55ea6c509d0b49eea8de7094a1023668`,
UD-Q4_K_XL production/BF16, warm PLE and chunk1024, interleaved unprofiled
walls and profiled kernel sums cover 128 decode transitions at two depths.

| Case | Wall ms/step | Kernel sum ms/step | Estimated remainder ms/step |
| --- | ---: | ---: | ---: |
| code-p512 | 47.700 | 44.242 | 3.457 |
| code-p4096 | 55.946 | 45.050 | 10.896 |

The remainder is the difference between separate measurements, not a directly
observed host gap. Its cause is unresolved. This is a diagnostic, not a speedup
or production promotion; defaults are unchanged.
[Protocol, identity checks and artifact](results/2026-10-07-qwen4exp-de11-paired-decode-wall-kernel/README.md).

## Qwen4Exp QA-6 raw-index key ring audit

The current QSA index owner stores raw FP32 index keys at 6,144 B/token across
12 QSA layers: 1.50 GiB at native 262K context. The full index owner is 1.896
GiB before KV, recurrent-state and scratch owners. An audit found that raw keys
are written by append paths, read only when newly completed blocks are pooled,
and ordinary scoring reads the already-incremental pooled bank. Cursor rollback
restores the logical count and pooled count; production transactions snapshot
recurrent state rather than copying the full raw-key history.

A raw-key ring remains a possible memory-saving representation, but it changes
state and snapshot ownership. The current tests do not cover ring wrap,
partial-block leftovers, dirty restore destinations, ring eviction, or pooled
history lifetime under c2. No code, allocator, snapshot format or default
changed. Reopen only if raw-key memory becomes binding in the native capacity
ledger, then qualify a declared ring variant against full logits/KV/recurrent/
index state, rollback, lifecycle, 2051/2052 and c2 gates. [Audit and artifact](results/2026-10-06-qwen4exp-qa6-raw-key-ring/README.md).

## Qwen3.8 Flash Next host-sized routed-grid diagnostic

Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, UD-Q4_K_XL,
production/BF16/chunk4096. Six natural cases across four categories and
p512/p1024/p4096 supply 30 Q4/Q5_1 owner cases with six counterbalanced
pairs each. Downloading the exact tile total reduces grids by 8.03–34.75%
but does not improve the charged operation.

| Boundary | Static sum of owner medians ms | Host-sized ms | Change |
| --- | ---: | ---: | ---: |
| Tile-map, risk, repair and Q4 SiLU | 557.760 | 559.006 | +0.223% |

All 420 replay calls preserve repaired outputs, risk membership, maps and
input bytes; teardown is clean. Twenty-eight medians are slower and neither
positive median wins both order strata. Q8 already uses the exact host-sized
total. The serialized readback candidate is rejected; defaults are unchanged.
This aggregate is not model wall, and overlapping readback behind independent
work is untested.
[Protocol and artifact](results/2026-10-06-qwen4exp-rt2-host-grid/README.md).

## Qwen3.8 Flash Next first-scratch decode diagnostic

Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, UD-Q4_K_XL,
real layer4 weights and synthetic top-k10 decode activations/routes. Sixteen
fresh-process sham/scratch runs measure the original 36-byte GDN and 92-byte
F32 dense-wide triggers before zero-private Q4_K gate/up and Q8_0 down victims.

| Trigger / victim | Scratch after/before range | Sham after/before range |
| --- | ---: | ---: |
| GDN / Q4 gate-up | 0.97600–0.98272 | 0.97518–0.99822 |
| GDN / Q8 down | 0.98965–1.02339 | 0.98063–0.98278 |
| Dense-wide / Q4 gate-up | 0.97557–0.97979 | 0.97549–0.97801 |
| Dense-wide / Q8 down | 0.98041–1.00065 | 0.98099–0.99999 |

All outputs are exact and finite; trigger checks pass. Four cached traces
confirm first queue allocations of 1,638,400/3,932,160 bytes between baseline
and trigger, with post-victim calls on the same queue. No multi-fold penalty
appears for these pairs. The small Q8/GDN effect is unresolved; this is not
universal throttle clearance or a performance improvement. No defaults change.
[Protocol, timing correction and artifact](results/2026-10-06-qwen4exp-x5-decode-victims/README.md).

## Qwen3.8 Flash Next checked Q4 gate/up index diagnostic

On Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, the diagnostic
checked-int32 Q4_K gate/up sibling preserves the int64 host/map ABI and the
wide parent's three-plane arithmetic, risk criterion and exact repair. It
passes the focused bounds, correctness and lifecycle checks, but loses the
wide parent in all 18 natural complete-operation medians by +0.089% to
+0.474%. The sibling is not selected in production; the wide parent remains
the default.

[Protocol and artifact](results/2026-10-06-qwen4exp-q4-narrow-index/README.md).


Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, UD-Q4_K_XL,
measures a diagnostic F16-input Q8_0 HC-down GEMM sibling at K10240/N320.
It computes zero-padded row fragments without K-loop branches while keeping
load/store bounds and valid-row arithmetic. Production admission is
reported separately above.

| Natural input | Parent owner ms | Padded owner ms | Speedup |
| --- | ---: | ---: | ---: |
| code p512 | 55.228 | 42.099 | 1.312x |
| code p1024 | 56.171 | 42.510 | 1.321x |
| code p4096 | 188.502 | 138.471 | 1.361x |

All 420 natural calls across six cases are exact, repeatable and preserve
input/weight bytes; teardown is leak-free. Private scratch 92→0 bytes/lane,
spills 58→0. CPU-reference/guard tests and cached trace pass. These are
complete-GEMM sub-window timings, not model-wall rates. The full-model
qualification and engine A/B are reported separately above.
[Protocol and artifacts](results/2026-10-06-qwen4exp-dense-wide-padded-screen/README.md).

## Qwen3.8 Flash Next ordered router DPP operation screen

On Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, UD-Q4_K_XL
real F32 router weights at layers 0/22/47, synthetic activations and 20
counterbalanced pairs per case, the same-tree DPP leaf improves complete
router logits plus top-10 selection with exact logits/IDs/routing.

| Rows | Parent ms | Candidate ms | Speedup |
| ---: | ---: | ---: | ---: |
| 512 | 1.558–1.561 | 1.335–1.336 | 1.167–1.169x |
| 1024 | 3.062–3.078 | 2.615–2.626 | 1.167–1.172x |
| 4096 | 12.970–12.974 | 11.410–11.423 | 1.135–1.137x |

Thirty-two GPU operation tests pass and cached trace confirms the leaf.
The full-model correctness and prefill results are reported separately above.
[Protocol and artifacts](results/2026-10-05-qwen4exp-router-dpp/README.md).

## Qwen3.8 Flash Next current prefill owner diagnostic after DP-5

On Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, clean source
`3e166ef12`, production UD-Q4_K_XL/BF16 `code-p4096` at chunk4096
attributes all 2,691 launches per pass. Two separately marked cached-only
profiler windows have kernel unions 12.443/12.438 s. Warm/profile final
logits match and teardown is leak-free; the named publisher runs 70 times and
zero HC-down staging casts remain. This is diagnostic attribution, not a
throughput comparison.

| Kernel owner | Mean ms/pass | Kernel-union share |
| --- | ---: | ---: |
| Dense F32 pipelined DPP coltile | 2241.114 | 18.01% |
| MoE Q4_K gate/up iu8 risk | 2218.615 | 17.83% |
| Q8_0 GR-up ordered DPP | 1571.855 | 12.63% |
| MoE Q5_1 down iu8 risk | 1206.535 | 9.70% |
| Checked-index GDN recurrence | 743.301 | 5.97% |
| Router F32 ordered DPP | 544.003 | 4.37% |
| Q5_1 sparse exact down repair | 535.045 | 4.30% |
| Full-attention context | 454.615 | 3.65% |
| Sparse attention rows | 448.076 | 3.60% |
| Padded dense-wide HC-down tails | 187.558 | 1.51% |
| Grouped-norm F32/F16 publisher | 119.042 | 0.96% |

[Protocol and artifacts](results/2026-10-06-qwen4exp-post-dp5-prefill-owners/README.md).

## Qwen3.8 Flash Next GR-up DPP operation screen

On physical host `gfx1151` (`55ea6c509d0b49eea8de7094a1023668`), Radeon
8060S, UD-Q4_K_XL, the ordered data-parallel primitive (DPP) reduction
preserves both F32 outputs and improves the complete GR-up composite on
real Q8_0 attention/FFN up weights from layers 0 and 22. Twenty
counterbalanced pairs per case, K=320, N=10240, synthetic F32 activations.

| Rows | Wave-scale parent (ms) | DPP candidate (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 512 | 3.219–3.232 | 2.061–2.091 | 1.539–1.564x |
| 1024 | 6.346–6.392 | 4.056–4.086 | 1.553–1.570x |
| 4096 | 24.767–24.870 | 15.968–15.981 | 1.550–1.556x |

All 12 engine state/KV cases pass exactly with measured route engagement.
The DPP owner is now selected by the measured production profile after the
tracked-clean engine A/B above. These table values remain operation-level
results, not model throughput rates.
[Protocol, correctness and artifacts](results/2026-10-05-qwen4exp-gr-dpp-reduction/README.md).

## Maintenance contract

Update this file whenever a benchmark artifact is retained or a comparison
baseline changes:

1. Update the `Last updated` line at the top.
2. Add or replace the row for the relevant `(model, quant, backend, workload,
   policy)` tuple.
3. Link the compact JSON artifact in `benchmarks/results/` when the row is a
   hipEngine measurement.
4. Include correctness status, memory, command/source, and the date the row was
   last refreshed.
5. Add a short reverse-chronological one-liner to `benchmarks/CHANGELOG.md` in the form: model / quant / workload, metric `old -> new`, percent delta, reason/change, and artifact/source.
6. Keep blocked/rejected attempts in JSON artifacts and `WORKLOG.md`; do not put
   them in "current fastest" tables unless clearly marked as blocked/rejected.

A row is not retained unless it satisfies `docs/BENCHMARK.md`: exact command,
hardware/software context, workload shape, correctness gate, repeated-run stats
where applicable, and post-run quality gates.

## README sweep test procedure

Use this procedure for hardware comparison reports such as
[`7900XTX.md`](7900XTX.md), and for refreshing the hipEngine-vs-llama.cpp sweep
families represented in this rollup. Unless a row also satisfies the full
`docs/BENCHMARK.md` correctness/repetition requirements, keep it in the hardware
report and `WORKLOG.md` as diagnostic rather than promoting it to "current
fastest".

### 0. Rerunnable W7900/GPU0 README suite

The exact local runner for the W7900/GPU0 README refresh is
[`scripts/run_w7900_readme_refresh.sh`](../scripts/run_w7900_readme_refresh.sh).
It pins the current host's device mapping and binary paths while keeping repo
assets relative to `$REPO_ROOT` rather than leaving them implicit in shell
history:

- GPU target: `HIP_VISIBLE_DEVICES=0`, the AMD Radeon Pro W7900.
- amdgpu VRAM sampler target: `card1` (`44.984 GiB` on this host).
- llama.cpp HIP device: `-dev ROCm0` after `HIP_VISIBLE_DEVICES=0` hides the
  RX 7900 XTX.
- llama.cpp Vulkan device: `-dev Vulkan0` / concurrency `--gpu 0`, which maps to
  the W7900 in `llama-bench --list-devices` and `llama-server` on this host.
- hipEngine stack: clean TheRock ROCm 7.13 from
  `~/mambaforge/envs/therock/bin/python3.12`.
- vLLM stack: local source build in `~/mambaforge/envs/vllm`, served via
  OpenAI API on `127.0.0.1:8008`.
- llama.cpp Q4_K_M model default: `$REPO_ROOT/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`,
  with a host-local fallback to `~/hipEngine/...` when running from a
  clean detached worktree that does not contain the large untracked GGUF. For
  MTP comparisons this should be the MTP-bearing Unsloth GGUF from
  [`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF?show_file_info=Qwen3.6-35B-A3B-UD-Q4_K_M.gguf),
  not the older non-MTP file with the same basename. Set
  `LLAMACPP_Q4KM_MODEL=/path/to/model.gguf` to override explicitly.

Recommended clean-worktree invocation:

```bash
RUN_TAG=$(date -u +%Y%m%d-%H%M%S)
git worktree add --detach "/tmp/hipengine-readme-w7900-${RUN_TAG}" HEAD
OUTDIR=~/hipEngine/benchmarks/results \
RUN_TAG="$RUN_TAG" \
REPO_ROOT="/tmp/hipengine-readme-w7900-${RUN_TAG}" \
  "/tmp/hipengine-readme-w7900-${RUN_TAG}/scripts/run_w7900_readme_refresh.sh" all
```

Run individual phases when debugging or refreshing a subset:

```bash
scripts/run_w7900_readme_refresh.sh hipengine
scripts/run_w7900_readme_refresh.sh llamacpp
scripts/run_w7900_readme_refresh.sh concurrency
scripts/run_w7900_readme_refresh.sh vllm      # starts server, runs client, stops server
```

The script writes compact artifacts under `benchmarks/results/` and detailed
logs/env capture under `/tmp/hipengine-readme-runs/$RUN_TAG/`. It also prebuilds
hipEngine JIT kernels once before the measured resident sweeps, then reruns the
measured rows with `--require-cached-build` so compiler work is not part of the
measurement path.

### 1. Capture environment first

Record the following before running benchmarks:

```bash
git status -sb
uname -a
python3 --version
rocminfo | grep -E 'Name:|gfx' | head -12
rocm-smi --showproductname --showdriverversion --showvbios --showpower \
  --showmeminfo vram --showuse --showtemp --showclocks --showprofile \
  --showvoltage --showpids
rocm-smi -P -o -c -l -M --showmemvendor --showmclkrange --showsclkrange \
  --showbus --showmetrics
vulkaninfo --summary | head -80
/opt/rocm/bin/hipcc --version > /tmp/hipengine-hipcc-version.txt
```

Also record the exact hipEngine commit, llama.cpp HIP/Vulkan commits and
`llama-bench --version`, GPU VBIOS, VRAM size/vendor, power limit, and any
undervolt/overdrive settings (`OD_SCLK`, `OD_MCLK`, `OD_VDDGFX_OFFSET`).

For W7900 PARO/GGUF topline refreshes, retained hipEngine JIT runs must use the
hermetic TheRock ROCm 7.13 wrapper in `scripts/run_w7900_readme_refresh.sh`
(or an exact `env -i` equivalent). Using only the TheRock Python plus a cached
compiler-version file is not enough: on 2026-06-21, a non-hermetic direct shell
GGUF Q4_K_M run reproduced the known W7900 symptom where prefill fell by
`~8–23%` while decode and IDs stayed in-family. The system `/opt/rocm` 7.2 stack
is useful as a diagnostic, but GGUF prefill is compiler/runtime-sensitive and
must not be mixed into retained comparison tables.

A follow-up ROCm 7.14 nightly diagnostic (`HIP version:
7.14.60850-1b2a555677`) is recorded but not promoted: PARO changed within a
mixed `+1.1%` to `-4.5%` band across the four README shapes, GGUF Q4_K_S prefill
regressed `-14.2% / -12.9% / -9.8% / -4.4%`, and the retained MTP B=1 artifact
stayed exact but slowed from `14.134 -> 14.595 ms/cycle`. See the ROCm 7.14
diagnostic artifacts linked from the changelog.

```bash
PY=~/mambaforge/envs/therock/bin/python3.12
ROOT=$("$PY" -m rocm_sdk path --root)
env -i HOME=$HOME USER=$USER LOGNAME=$LOGNAME SHELL=$SHELL TERM=${TERM:-xterm} \
  PATH="$ROOT/bin:~/mambaforge/envs/therock/bin:/usr/local/bin:/usr/bin:/bin" \
  LD_LIBRARY_PATH="$ROOT/lib:~/mambaforge/envs/therock/lib/python3.12/site-packages/_rocm_sdk_core/lib:~/mambaforge/envs/therock/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx110X_all/lib" \
  HIP_PATH="$ROOT" ROCM_PATH="$ROOT" HIP_LIB_PATH="$ROOT/lib" HIP_INCLUDE_PATH="$ROOT/include" \
  HSA_OVERRIDE_GFX_VERSION=11.0.0 \
  "$ROOT/bin/hipcc" --version > /tmp/hipengine-hipcc-version-713.txt
```

### 2. Run the common sweep shapes

Use rows as workload shapes and columns as engines in the hardware report. The
standard README sweep shapes are `512/128`, `1K/128`, `4K/128`, `32K/128`,
`64K/128`, and `128K/128`; the compact root README table currently displays the
subset with existing llama.cpp rows (`512/128`, `4K/128`, `32K/128`,
`128K/128`). HipEngine sweeps should load each resident model once for the whole
shape family and run 5 measured repetitions per shape, llama-bench style. Include
max-context compressed-KV rows (`64K/128`, `128K/128`) for hipEngine PARO INT8
KV and llama.cpp `Q8_0` KV when available. For retained W7900 hipEngine rows,
prefer the wrapper command below over hand-copying snippets:

```bash
RUN_TAG=$(date -u +%Y%m%d-%H%M%S) scripts/run_w7900_readme_refresh.sh hipengine
```

The lower-level commands that follow are useful for shape-specific diagnostics,
but they must be run inside the same hermetic `THEROCK_ENV` wrapper from that
script before their numbers can replace README/rollup rows.

hipEngine PARO BF16 KV:

```bash
PARO=~/.cache/huggingface/hub/models--shisa-ai--Qwen3.6-35B-A3B-PARO-packed/snapshots/437eba06df05aad71a4dacdcaf3fff70ae1ee8a1
# Historical artifacts before 2026-06-14 may show the older
# Qwen3.6-35B-A3B-PARO-full4096-e5-packed snapshot name; it is the same packed
# PARO architecture used by the canonical public topline model.
HIP_VISIBLE_DEVICES=0 PYTHONPATH=. "$PY" scripts/qwen35_readme_sweep.py \
  --engine paro --model "$PARO" --backend hip_gfx1100 \
  --shared-expert-format packed_paro_w4 --token-id 9707 \
  --workloads 512/128 1K/128 4K/128 32K/128 64K/128 128K/128 \
  --warmup-runs 2 --measured-runs 5 --warmup-decode-tokens 4 \
  --compiler-version-file /tmp/hipengine-hipcc-version-713.txt --require-cached-build \
  --attn-aotriton-min-tokens 512 --graph-replay-decode \
  --json "benchmarks/results/<date>-<gpu>-hipengine-paro-bf16kv-readme-sweep.json"
```

For max-context PARO INT8 KV, add:

```bash
--kv-storage int8_per_token_head --kv-scale-dtype fp16 --kv-scale-granularity per_token_head
```

hipEngine GGUF Q4_K_M:

```bash
GGUF_M=/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
HIPENGINE_GGUF_DECODE_REPACK=1 \
HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version-713.txt \
PYTHONPATH=. "$PY" scripts/qwen35_readme_sweep.py \
  --engine gguf --model "$GGUF_M" --quant gguf_q4_k_m \
  --workloads 512/128 1K/128 4K/128 32K/128 64K/128 128K/128 \
  --warmup-runs 2 --measured-runs 5 --warmup-decode-tokens 1 \
  --force-bulk-prefill --bulk-prefill-attention-mode bulk \
  --use-wmma-prefill --use-gemv-decode --no-graph-replay-decode \
  --compiler-version-file /tmp/hipengine-hipcc-version-713.txt --require-cached-build \
  --json "benchmarks/results/<date>-<gpu>-hipengine-gguf-q4km-readme-sweep.json"
```

llama.cpp HIP/Vulkan, with peak VRAM sampling:

```bash
MODEL=/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
HIP_VISIBLE_DEVICES=0 python scripts/llamacpp_bench_with_peak.py \
  --llama-bench ~/llama.cpp/llama.cpp-hip/build/bin/llama-bench \
  --model "$MODEL" --backend hip \
  --workloads 512/128 1K/128 4K/128 32K/128 64K/128 128K/128 \
  --repetitions 1 --ngl 99 --flash-attn 1 \
  --cache-type-k f16 --cache-type-v f16 --poll 10 --card-name card1 \
  --extra-args "-dev ROCm0" \
  --output benchmarks/results/<date>-<gpu>-llamacpp-hip-q4km-f16kv-sweep.json

python scripts/llamacpp_bench_with_peak.py \
  --llama-bench ~/llama.cpp/llama.cpp-vulkan/build/bin/llama-bench \
  --model "$MODEL" --backend vulkan \
  --workloads 512/128 1K/128 4K/128 32K/128 64K/128 128K/128 \
  --repetitions 1 --ngl 99 --flash-attn 1 \
  --cache-type-k f16 --cache-type-v f16 --poll 10 --card-name card1 \
  --extra-args "-dev Vulkan0" \
  --output benchmarks/results/<date>-<gpu>-llamacpp-vulkan-q4km-f16kv-sweep.json
```

For llama.cpp max-context compressed-KV rows, rerun the wrapper with
`--workloads 64K/128 128K/128 --cache-type-k q8_0 --cache-type-v q8_0`.

Concurrency comparison rows use the same W7900/GPU0 mapping. The script's
`concurrency` phase expands to these commands:

```bash
HIP_VISIBLE_DEVICES=0 PYTHONPATH=. "$PY" scripts/qwen35_concurrency_decode_sweep.py \
  --model "$PARO" \
  --fixture /tmp/hipengine-prebench/fixtures/qwen36_paro_8x512_prompt_ids.json \
  --compiler-version-file /tmp/hipengine-hipcc-version-713.txt \
  --prompt-length 512 --decode-tokens 128 --warmup-decode-tokens 8 \
  --concurrencies 1,2,4,8 --reps 3 \
  --work-dir /tmp/hipengine-readme-runs/<run-tag>/hipengine-concurrency-work \
  --json benchmarks/results/<date>-w7900-gpu0-readme-refresh-<run-tag>-hipengine-concurrency-w7900/summary.json

python scripts/llamacpp_vulkan_concurrency_sweep.py \
  --repo ~/llama.cpp/llama.cpp-vulkan \
  --server-bin ~/llama.cpp/llama.cpp-vulkan/build/bin/llama-server \
  --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --fixture /tmp/hipengine-prebench/fixtures/qwen36_paro_8x512_prompt_ids.json \
  --gpu 0 --prompt-length 512 --decode-tokens 128 --ctx-per-seq 1024 \
  --concurrencies 1,2,4,8 --reps 3 \
  --work-dir /tmp/hipengine-readme-runs/<run-tag>/llamacpp-vulkan-concurrency-work \
  --json benchmarks/results/<date>-w7900-gpu0-readme-refresh-<run-tag>-llamacpp-vulkan-concurrency-w7900/summary.json
```

The vLLM comparison is a server/client split. Start the pinned local source-build
server on W7900/GPU0:

```bash
HIP_VISIBLE_DEVICES=0 \
TORCHINDUCTOR_AUTOGRAD_CACHE=0 \
HSA_NO_SCRATCH_RECLAIM=1 \
~/mambaforge/envs/vllm/bin/vllm serve \
  palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4 \
  --host 127.0.0.1 --port 8008 \
  --served-model-name qwen36-gptq-int4 \
  --dtype bfloat16 \
  --max-model-len 128000 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager
```

Then run the OpenAI client sweep:

```bash
~/mambaforge/envs/vllm/bin/python \
  scripts/vllm_openai_concurrency_sweep.py \
  --url http://127.0.0.1:8008 \
  --model qwen36-gptq-int4 \
  --fixture /tmp/hipengine-prebench/fixtures/qwen36_paro_8x512_prompt_ids.json \
  --prompt-length 512 --decode-tokens 128 --warmup-decode-tokens 8 \
  --concurrencies 1,2,4,8 --reps 3 \
  --json benchmarks/results/<date>-w7900-gpu0-readme-refresh-<run-tag>-vllm-localbuild-gptq-int4-concurrency-c1-c8-w7900.json
```

### 3. PARO regression spot-check

When a sweep suggests PARO changed unexpectedly, compare the current tree against
the v0.1.1/pre-GGUF tag on the same machine and ROCm environment rather than
mixing W7900 and RX 7900 XTX artifacts:

```bash
git worktree add --detach /tmp/hipengine-v0.1.1-paro-check v0.1.1
cd /tmp/hipengine-v0.1.1-paro-check
PYTHONPATH=$PWD "$PY" scripts/qwen35_paro_bench.py \
  --model "$PARO" --prompt-length 512 --token-id 9707 \
  --decode-tokens 128 --warmup-decode-tokens 1 \
  --compiler-version-file /tmp/hipengine-hipcc-version.txt \
  --attn-aotriton-min-tokens 512 --graph-replay-decode \
  --json ~/hipEngine/benchmarks/results/<date>-<gpu>-v0.1.1-hipengine-paro-bf16kv-512-128.json
```

Repeat for at least `4096/128`. Compare against the same-shape current-tree
rerun and retain a compact summary artifact with the measured fields and exact
commands. The 2026-05-23 RX 7900 XTX check found no GGUF
merge code regression at those shapes: current prefill was `-0.61%` at both
512/128 and 4K/128 versus v0.1.1, while decode was `+2.75%` at 512/128 and
`-0.18%` at 4K/128. Both same-environment runs were much slower than older
W7900/v0.1.1 artifacts and the 2026-05-21 RX diagnostic, which points to run
environment / clocks / measurement protocol rather than the GGUF merge itself.

### 4. Report and validation

Create or update a per-hardware report (`benchmarks/7900XTX.md`, etc.) with:

- date, hardware, power/UC/OD settings, kernel/ROCm/Vulkan/llama.cpp metadata;
- exact command templates and linked JSON artifacts;
- topline tables with engines as columns and sweep shapes as rows;
- blocked/OOM rows clearly marked with compact blocked artifacts;
- a note distinguishing diagnostic single-run rows from accepted performance
  rows.

Before committing, parse every new JSON and re-read the markdown:

```bash
python3 - <<'PY'
import glob, json
for p in glob.glob('benchmarks/results/<date>-<gpu>-*.json'):
    json.load(open(p))
print('json ok')
PY
git diff --check
```

## Current fastest hipEngine rows

| Model | Quant | Backend | Workload | Prefill tok/s | Decode tok/s | Peak GiB | Correctness | Artifact | Last updated | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | `hip_gfx1100` RX 7900 XTX scheduler native compact batch | c=8 512/128 retained native E2E | 2647.181 | 212.093 | 20.499 | generated-token equality vs independent c=1 `[137×8]`; primitive c=8 GPU correctness passed; rocprof provenance, c=1/serial scaling, projection dispatch, observed buckets, and stable block-id gates passed | [`benchmarks/results/2026-06-02-hipengine-qwen35-native-c8-exact-profile/profiled-retained-c8.json`](results/2026-06-02-hipengine-qwen35-native-c8-exact-profile/profiled-retained-c8.json) | 2026-06-02 | First accepted native c>1 retained PARO row. Exact `HIP_VISIBLE_DEVICES=1` c=8 command on RX 7900 XTX; per-request decode `26.512 tok/s`; aggregate decode is `1.584×` c=1 and `2.031×` serial bridge. Graph replay evidence is not required here because `replay_kernel_hits=0`. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | `hip_gfx1100` RX 7900 XTX scheduler native compact batch | c=4 512/128 retained native E2E | 3043.701 | 155.987 | 19.143 | generated-token equality vs independent c=1 `[137×4]`; primitive c=4 GPU correctness passed; rocprof provenance, c=1/serial scaling, projection dispatch, observed buckets, and stable block-id gates passed | [`benchmarks/results/2026-06-02-hipengine-qwen35-native-c4-profiler-preflight/native-diagnostic-c4.json`](results/2026-06-02-hipengine-qwen35-native-c4-profiler-preflight/native-diagnostic-c4.json) | 2026-06-02 | Exact `HIP_VISIBLE_DEVICES=1` c=4 command on RX 7900 XTX; per-request decode `38.997 tok/s`; aggregate decode is `1.172×` c=1 and `1.414×` serial bridge. Projection dispatch uses c=4 `batch` evidence at `1.183×` row-GEMV. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | `hip_gfx1100` W7900 TheRock 7.13 GGUF resident decode-repack session | 512/128 README sweep WMMA prefill + GEMV eager decode | 654.0 | 35.8 | 25.492 | Effective WMMA prefill + GEMV decode true; decode-repack on; GGUF graph replay retired; stable final IDs `[9707]*5`; `performance_claim=false` | [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json) | 2026-07-07 | Current clean-worktree eager rerun supersedes retired graph-derived rows. Prefill `2109.6 -> 654.0 tok/s` (-69.0%) and decode `106.5 -> 35.8 tok/s` (-66.3%) vs 2026-06-21; tracked peak `24.985 -> 25.492 GiB`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | `hip_gfx1100` W7900 TheRock 7.13 GGUF resident decode-repack session | 1K/128 README sweep WMMA prefill + GEMV eager decode | 664.6 | 35.6 | 25.492 | Effective WMMA prefill + GEMV decode true; decode-repack on; GGUF graph replay retired; stable final IDs `[9707]*5`; `performance_claim=false` | [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json) | 2026-07-07 | Prefill `2331.3 -> 664.6 tok/s` (-71.5%) and decode `95.8 -> 35.6 tok/s` (-62.8%) vs 2026-06-21; tracked peak `24.985 -> 25.492 GiB`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | `hip_gfx1100` W7900 TheRock 7.13 GGUF resident decode-repack session | 4K/128 README sweep WMMA prefill + GEMV eager decode | 668.1 | 34.8 | 25.492 | Effective WMMA prefill + GEMV decode true; decode-repack on; GGUF graph replay retired; stable final IDs `[9707]*5`; `performance_claim=false` | [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json) | 2026-07-07 | Prefill `2332.8 -> 668.1 tok/s` (-71.4%) and decode `97.1 -> 34.8 tok/s` (-64.1%) vs 2026-06-21; tracked peak `24.985 -> 25.492 GiB`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | `hip_gfx1100` W7900 TheRock 7.13 GGUF resident decode-repack session | 32K/128 README sweep auto-tune chunked prefill + GEMV eager decode | 635.3 | 35.2 | 25.492 | Effective WMMA prefill + GEMV decode true; decode-repack on; GGUF graph replay retired; stable final IDs `[9707]*5`; auto-tune chunked prefill; `performance_claim=false` | [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json) | 2026-07-07 | Prefill `1799.8 -> 635.3 tok/s` (-64.7%) and decode `84.9 -> 35.2 tok/s` (-58.6%) vs 2026-06-21; tracked peak `24.985 -> 25.492 GiB`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | `hip_gfx1100` W7900 TheRock 7.13 GGUF resident decode-repack session | 64K/128 README sweep auto-tune chunked prefill + GEMV eager decode | 578.7 | 35.6 | 25.492 | Effective WMMA prefill + GEMV decode true; decode-repack on; GGUF graph replay retired; stable final IDs `[9707]*5`; auto-tune chunked prefill; `performance_claim=false` | [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json) | 2026-07-07 | Prefill `1398.1 -> 578.7 tok/s` (-58.6%) and decode `72.4 -> 35.6 tok/s` (-50.9%) vs 2026-06-21; tracked peak `24.985 -> 25.492 GiB`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | `hip_gfx1100` W7900 TheRock 7.13 GGUF resident decode-repack session | 128K/128 README sweep auto-tune chunked prefill + GEMV eager decode | 490.3 | 35.4 | 25.492 | Effective WMMA prefill + GEMV decode true; decode-repack on; GGUF graph replay retired; stable final IDs `[9707]*5`; auto-tune chunked prefill; `performance_claim=false` | [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json) | 2026-07-07 | Prefill `971.1 -> 490.3 tok/s` (-49.5%) and decode `57.2 -> 35.4 tok/s` (-38.1%) vs 2026-06-21; tracked peak `24.985 -> 25.492 GiB`. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | `hip_gfx1100` GGUF resident session | 512/128 | 3279.030 | 179.044 | 0.937 | public E2E fixture passed, finite logits, no torch import | [`2026-05-17-hipengine-gguf-bulk-prefill-q4km-accepted.json`](results/2026-05-17-hipengine-gguf-bulk-prefill-q4km-accepted.json) | 2026-05-17 | Bulk prefill + graph decode, capture excluded; same resident path is used by public GGUF `LLM.generate()`. Prefill is +33.8% vs Qwen3.6 packed PARO comparison row (`2451.2 tok/s`); cross-model threshold, not a 35B/PARO equivalence claim. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | `hip_gfx1100` GGUF resident session | 4K/128 | 3599.717 | 85.702 | 1.608 | public E2E fixture passed, finite logits, no torch import | [`2026-05-17-hipengine-gguf-bulk-prefill-q4km-accepted.json`](results/2026-05-17-hipengine-gguf-bulk-prefill-q4km-accepted.json) | 2026-05-17 | Bulk prefill + graph decode, capture excluded; same resident path is used by public GGUF `LLM.generate()`. Prefill is +35.0% vs Qwen3.6 packed PARO comparison row (`2666.7 tok/s`); cross-model threshold, not a 35B/PARO equivalence claim. |

## hipEngine vs llama.cpp HIP/Vulkan Q4_K_M comparison (W7900 GPU0, same model)

Same MTP-bearing Qwen3.6-35B-A3B `UD-Q4_K_M.gguf` on the same AMD Radeon Pro W7900 (48 GiB).
hipEngine: decode-repack + WMMA prefill + GEMV eager decode, hermetic TheRock 7.13 wrapper, 2 warmups + 5 measured runs (2026-07-07 clean-worktree rerun; tracked peak 25.492 GiB). GGUF graph replay is retired, and current bulk prefill uses the correctness-first GDN decode-order fallback instead of the older split chain, so these rows supersede older graph/split-chain-derived rows.
llama.cpp HIP: ngl=99, flash-attn=1, f16 KV cache, build `263cc04a5`.
llama.cpp Vulkan: ngl=99, flash-attn=1, f16 KV cache, RADV NAVI31.

| Workload | hipEngine PF | llama HIP PF | llama VK PF | hipEngine DC | llama HIP DC | llama VK DC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512/128 | 654 | 2503 (-73.9%) | 2731 (-76.1%) | 35.8 | 79.6 (-55.0%) | 107.2 (-66.6%) |
| 1K/128 | 665 | 2424 (-72.6%) | 2643 (-74.9%) | 35.6 | 79.5 (-55.2%) | 106.9 (-66.7%) |
| 4K/128 | 668 | 2295 (-70.9%) | 2540 (-73.7%) | 34.8 | 78.6 (-55.7%) | 102.7 (-66.1%) |
| 32K/128 | 635 | 1681 (-62.2%) | 1951 (-67.4%) | 35.2 | 72.2 (-51.3%) | 91.5 (-61.6%) |
| 64K/128 | 579 | 1319 (-56.1%) | 1417 (-59.2%) | 35.6 | 66.4 (-46.4%) | 83.1 (-57.2%) |
| 128K/128 | 490 | 913 (-46.3%) | 1076 (-54.4%) | 35.4 | 57.7 (-38.6%) | 70.5 (-49.7%) |

Artifacts:
- hipEngine: [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-hipengine-gguf-q4km-5run.json)
- hipEngine GGUF GDN audit: [`2026-07-07-w7900-gpu0-gguf-q4km-current-gdn-audit.json`](results/2026-07-07-w7900-gpu0-gguf-q4km-current-gdn-audit.json)
- llama.cpp HIP: [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-llamacpp-hip-q4km-f16kv.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-llamacpp-hip-q4km-f16kv.json)
- llama.cpp Vulkan: [`2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-llamacpp-vulkan-q4km-f16kv.json`](results/2026-07-07-w7900-gpu0-readme-refresh-20260707-104756-llamacpp-vulkan-q4km-f16kv.json)

## MTP / DFlash Speculative Decode

### Qwen3.8-27B DFlash2 GGUF campaign (2026-08-19) — diagnostic / not promoted

> Loss attribution corrected 2026-08-22. The original row read MTP B3's
> `target_forward_rows / cycles` (3.85 verify rows per cycle) as its accepted
> tokens per cycle and concluded DFlash2 lost on acceptance. MTP B3 accepts
> **2.85** tokens/cycle (0.740 per verify row) against DFlash2 B3's 2.80 (0.700)
> — parity. The deficit is drafter + verify cost. See the Economics section of
> `docs/campaigns/QWEN38-27B-DFLASH2-CAMPAIGN.md`.

| Lane | Verdict | Context | AR tok/s | Speed tok/s | Ratio | Validation | Artifact | Notes |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B GGUF + z-lab DFlash2 B3 (optimum) | **diagnostic / not promoted, 3.1x below exact MTP B3** | gfx1151/Radeon 8060S, `Qwen3.8-27B-Q4_K_M.gguf`, native 5-layer drafter + top-16 selector, batched chain verify, full 10-prompt `mtpbench-code-general-ja.jsonl`, `max_new_tokens=40`, `--batch-verify --block-size 4` | 13.4 | 7.70 | **0.575x AR / 0.32x MTP B3** | AR-exact `10/10` rows (all outputs are greedy target predictions); recall@1 0.54-0.87, r@16 0.78-0.97 | [`2026-08-19-gfx1151-qwen38-27b-dflash2-b-sweep-d4-rejected.json`](results/2026-08-19-gfx1151-qwen38-27b-dflash2-b-sweep-d4-rejected.json) | B3 = 4-row verify is the B-sweep optimum: 7.70 tok/s (0.575x AR) as measured here, 8.85 (0.66x) after the later retained Q6 amortized select fix; B5 = 4.26 (0.32x), B7 = 3.58 (0.27x). **Acceptance is at parity with MTP** (2.80 vs 2.85 tokens/cycle; 0.700 vs 0.740 per verify row) — the deficit is cost: drafter forward+select ~130 ms/cycle (~96 ms post-Q6-select) vs MTP's 2.37 ms proposal, plus a verify at 166 ms/4 rows vs MTP's 111 ms/3.85 rows on a different target file (`Q4_K_S`), harness and token budget, with DFlash2-only 5-layer tap capture inside the timed region. The 620 ms 8-row verify is the `_PACK8_ROWTILE_MAX_ROWS = 4` admission cliff (~8.0 full weight sweeps, one re-read per row) rather than quadratic attention; the rowtile-8 fix (620 -> 310 ms) was reverted as AR-divergent and never root-caused, and is what makes the deep chain uneconomical. Zeroing the drafter leaves 1.26x AR at DFlash2's own verify cost but ~1.88x at MTP's, so the ceiling is implementation-bound, not model-bound. Drafter BF16 residency 3.584 GiB (+~3.6 GiB GTT over closed B3 15.899 GiB, within APU budget). Rerun plan N1-N4 (GPU-blocked) and full record: `docs/campaigns/QWEN38-27B-DFLASH2-CAMPAIGN.md` Economics. |

### Natural24 MTP vs AR concurrency diagnostic

These rows use Qwen3.6-35B-A3B GGUF Q4_K_M on gfx1151/Radeon 8060S,
`benchmarks/prompts/mtpbench-code-general-ja.jsonl`, reasoning off, greedy
sampling, `max_tokens=24`, and aggregate decode throughput for c>1. They are
diagnostic server/economics rows, not replacements for the retained exact
full-suite speed row above.

| Engine / path | c | AR serving/direct tok/s | MTP serving/direct tok/s | Ratio | Budget / route | Artifact / status |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| hipEngine exact direct suite | 1 | 54.80 | **52.13** | 0.951x | B1 fastest; B2 52.04, B5 50.65 | [`2026-07-03-ar-mtp-default-natural24-budget-sweep-c1.json`](results/2026-07-03-ar-mtp-default-natural24-budget-sweep-c1.json); diagnostic, does not supersede retained 10-cycle B5 row |
| hipEngine `llama-compat` direct suite | 1 | 54.79 | **71.52** | 1.3055x | B2 directcommit/no-copy | [`2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-f32head-full.json`](results/2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-f32head-full.json); direct suite, not server concurrency |
| hipEngine `llama-compat` server MTP | 1 | 41.13 | **45.38** | 1.103x | B2, 5 ms batch window, retained server route | [`MTP`](results/2026-07-06-hipengine-server-mtp-natural24-c1-bw5-current-refresh.json), [`AR`](results/2026-07-06-hipengine-server-ar-natural24-c1-bw5-current-refresh.json); current c=1 refresh supersedes the old zero-window pooled MTP c=1 diagnostic (**34.44 tok/s**) |
| hipEngine `llama-compat` server MTP | 2 | 66.39 | **70.53** | 1.062x | B2, 5 ms batch window, packed AR prefill/decode + startup ragged AR warmup + default GGUF AR route cap 4 + MTP route cap 4 + startup MTP prefill/verify warmup at widths 2/4 + default-on packed MTP prefill for eligible batches + MTP stream-draft + packed target verify with no-WMMA small-B body + chunked Q6_K rowtile LM-head for packed rows >6 + deferred packed verifier scatter | [`MTP`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-default-defer-scatter-resetfix-rerun.json), [`rowtile`](results/2026-07-06-hipengine-server-mtp-natural24-c2-bw5-rowtilechunk-verify-rerun.json), [`AR`](results/2026-07-06-hipengine-server-ar-natural24-c2-bw5-routecap4-arfix.json); deferred scatter keeps c=2 faster than same-server AR with unchanged economy |
| hipEngine `llama-compat` server MTP | 4 | 82.46 | **78.76** | 0.955x | same | [`MTP`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-default-defer-scatter-resetfix-rerun2.json), [`rowtile`](results/2026-07-06-hipengine-server-mtp-natural24-c4-bw5-rowtilechunk-verify-rerun.json), [`AR`](results/2026-07-06-hipengine-server-ar-natural24-c4-bw5-routecap4-arfix.json); deferred scatter moves retained c=4 **77.29 -> 78.76 tok/s** and matches llama.cpp HIP decode-only MTP c=4 **78.21 tok/s** on this diagnostic |
| hipEngine `llama-compat` server MTP | 8 | 81.94 | **79.61** | 0.972x | same; default GGUF AR and speculative MTP routes are both capped at four backend requests | [`MTP`](results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-default-defer-scatter-resetfix-rerun.json), [`rowtile`](results/2026-07-06-hipengine-server-mtp-natural24-c8-bw5-rowtilechunk-verify-rerun.json), [`AR`](results/2026-07-06-hipengine-server-ar-natural24-c8-bw5-routecap4-arfix.json); c=8 now moves **54.88 -> 65.79 -> 68.83 -> 76.46 -> 79.61 tok/s**. Verifier scatter is no longer material, while LM-head/sample remains the largest exposed verifier bucket. |
| llama.cpp HIP server B2 | 1 | 38.10 | **48.22** | 1.266x | `--spec-type draft-mtp --spec-draft-n-max 2` | [`2026-07-03-llamacpp-hip-mtp-natural24-c1.json`](results/2026-07-03-llamacpp-hip-mtp-natural24-c1.json); full-request/client aggregate, decode-only aggregate is 52.19/75.56 |
| llama.cpp HIP server B2 | 4 | 68.59 | **49.69** | 0.724x | same | [`2026-07-03-llamacpp-hip-mtp-natural24-c4.json`](results/2026-07-03-llamacpp-hip-mtp-natural24-c4.json); full-request/client aggregate, decode-only aggregate is 108.33/78.21 |
| llama.cpp HIP server B2 | 8 | 76.76 | **50.56** | 0.659x | same | [`2026-07-03-llamacpp-hip-mtp-natural24-c8.json`](results/2026-07-03-llamacpp-hip-mtp-natural24-c8.json); full-request/client aggregate, decode-only aggregate is 124.71/78.56 |
| llama.cpp Vulkan server B2 | 1 | 40.65 | **48.96** | 1.204x | same | [`2026-07-03-llamacpp-vulkan-mtp-natural24-c1.json`](results/2026-07-03-llamacpp-vulkan-mtp-natural24-c1.json); full-request/client aggregate, decode-only aggregate is 64.15/91.48 |
| llama.cpp Vulkan server B2 | 4 | 68.32 | **48.10** | 0.704x | same | [`2026-07-03-llamacpp-vulkan-mtp-natural24-c4.json`](results/2026-07-03-llamacpp-vulkan-mtp-natural24-c4.json); full-request/client aggregate, decode-only aggregate is 124.68/92.19 |
| llama.cpp Vulkan server B2 | 8 | 78.50 | **54.25** | 0.691x | same | [`2026-07-03-llamacpp-vulkan-mtp-natural24-c8.json`](results/2026-07-03-llamacpp-vulkan-mtp-natural24-c8.json); full-request/client aggregate, decode-only aggregate is 139.71/103.57 |

Current-HEAD scaling audit on the retained route measured MTP
**44.95/70.47/79.48/79.45 tok/s** at c=1/c=2/c=4/c=8
(`2026-07-06-hipengine-server-mtp-natural24-c*-bw5-scaling-audit*.json`),
with normal c>N economy (`draft=165`, `accepted=141`, accept rate **0.8545**).
Using the c=8 rerun, hipEngine GGUF MTP c8/c1 scaling is **1.768x**. That is
above the retained PARO native c8/c1 scaling row (**1.584x**) and the
llama.cpp MTP c8/c1 rows: HIP/Vulkan full-request **1.049x/1.108x** and
HIP/Vulkan decode-only **1.040x/1.132x**. This is a serving-scaling claim, not a
claim that MTP beats the now-stronger same-server AR row at every c.

For serving capability, `speculative_mtp.serving_route=true` is now available
only with `--speculative-mtp-serving opt_in` or `auto` and a GGUF model exposing
NextN tensors. The packed target verifier removed the old per-slot target-verify
blocker for c=2/c=4 and the warm chunked c=8 row; the newer default-on packed
AR prefill/decode path plus the default GGUF AR route cap closes the main server
AR c>N blocker. The remaining MTP work is no longer a c>N scaling blocker:
c=4/c=8 still trail same-server AR, and rows>=16 packed verifier/LM-head tuning
is the next path if we want MTP to beat AR at every concurrency.
The default-route batcher now coalesces compatible AR requests with composite
cancellation tokens. The retained AR route now uses
`HIPENGINE_GGUF_AR_PACKED_PREFILL=1` and
`HIPENGINE_GGUF_AR_PACKED_DECODE=1` by default. Prompt prefill packs slot-major
prompt rows, scatters final KV/recurrent state back to each session, and samples
only the final prompt row for each slot; decode then runs decode-shaped packed
resident target rows with deferred packed state scatter. Startup ragged-shape
warmup and capacity-based packed workspace reuse first lifted c=2/c=4, then the
route-specific four-request backend cap fixed c=8; the retained AR row is
**66.39/82.46/81.94 tok/s** at c=2/c=4/c=8, with full-access retry4 measuring
**66.34/82.53/82.09 tok/s**. The older one-token
packed-verifier AR diagnostic remains rejected because it imported and
scattered verifier state and captured linear-state rows every token.

| Lane | Status | Workload | Same-session AR tok/s | Spec tok/s | Ratio | Correctness | Artifact / source | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Qwen3.6-35B-A3B GGUF + hipEngine resident MTP minrows2 + p_min 0.5 + Q6_K T16 rowtile lm-head + parallel MTP attention | **perf retained / default suite route / current full-suite speed row** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, cycles=10, budgets B1-B5, default route (`resident-b1-probe-block-direct-cap32k-minrows2-pmin05`) plus Q6_K T16 small-B rowtile verify lm-head GEMV and the shared parallel `mtp_dense_attn_f32` draft-attention body, decode-repack/GEMV/WMMA/eager/greedy/reasoning-off enforced by `scripts/gguf_ar_mtp_suite.py --scope full` | **54.79** | **61.98** B5 (B4 60.76, B3 60.19, B2 59.34; `off` diagnostic 60.86) | **1.1312× AR** | `apple_to_apple_ok=true`; `mtp_beats_ar=true`; strict top-1 greedy; dense-attention gate passes (`tests/test_mtp_dense_attn_f32_gate.py`); rowtile bit-exact vs per-row decode (`tests/test_gguf_q6_k_t16_rowtile_gemv.py`, max_abs=0 rows 2-6); acc/output **0.535**, draft acceptance **0.723**, target rows/output **1.163** | [`2026-07-02-ar-mtp-default-parallelattn-full.json`](results/2026-07-02-ar-mtp-default-parallelattn-full.json), prior rowtile [`2026-06-30-ar-mtp-suite-full-rowtile-lmhead.json`](results/2026-06-30-ar-mtp-suite-full-rowtile-lmhead.json), prior shared-dual stage row [`2026-07-01-ar-mtp-stage-timing-b5-exact-q8shareddual-full.json`](results/2026-07-01-ar-mtp-stage-timing-b5-exact-q8shareddual-full.json) | Replacing the thread-0 resident dense-attention body with a block-parallel reduction moves exact default B5 **60.8 -> 61.98 tok/s**, cycle wall **16.496 -> 16.162 ms/output**, and draft drain **1.921 -> 1.899 ms/output**. The Q6_K rowtile verifier remains the larger exact-mode lever; the shared attention fix is retained because it is exact and non-regressive. |
| Qwen3.6-35B-A3B GGUF + hipEngine llama-compat device-chain dp4a + q6top1dp4a + q6-X8 selected-down + dense raw-Q8 dp4a all-sidecar + F32 `ssm_out` + router-row + resident initial KV + shared-gate row-dot + parallel MTP attention + draft-only dense-Q8 dp4a + llama-style direct partial commit + no-copy verifier capture | **diagnostic retained / active llama.cpp replication lane** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, `--mtp-route llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-denseq8all-x8top1-f32ssm-routerrow-draftdenseq8-draftonly-directcommit`, B2 fixed, `--cycles 24 --max-output-tokens 24`, `HIPENGINE_GGUF_VERIFY_CAPTURE_PREFILL_GDN=1`, shifted context replay + device MTP KV, no B1 probe/fallback, resident device-chain draft, dp4a verify, Q6 top-1 and dense-Q8 compat sidecars, full-accept and partial/reject captured-row direct commit, stage timings enabled | **54.79** | **71.52** B2 | **1.3055× AR** | `apple_to_apple_ok=true`; accuracy-traded compat route matching llama.cpp's normal MTP accept lifecycle, not the serial-exact contract. Acceptance is `acc/output 0.596`, draft acceptance `0.777`, target rows/output `1.171`; cycle wall is `14.005 ms/output` vs llama.cpp HIP rerun `14.269`, while request throughput is `71.52` vs llama.cpp `71.91`. Replay/commit is `0.044 ms/output` with **0** replay rows and **41** discarded rows over **240** output tokens. | Refreshed active route [`2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-f32head-full.json`](results/2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-f32head-full.json) (filename contains `f32head`, but route did not enable verifier-head top-1), prior BF16-head cyclecap24 [`2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-full.json`](results/2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-full.json), rejected verifier-head diagnostic [`2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-vlmheadtop1-full.json`](results/2026-07-03-ar-mtp-llama-compat-directcommit-nocopy-natural24-cyclecap24-vlmheadtop1-full.json), proposal compare [`2026-07-02-mtp-proposal-trace-compare-natural24-mixed-ja-en-translate.json`](results/2026-07-02-mtp-proposal-trace-compare-natural24-mixed-ja-en-translate.json), serial-exact A/B [`2026-07-02-hipengine-mtp-serialexact-natural24-mixed-ja-en-translate.json`](results/2026-07-02-hipengine-mtp-serialexact-natural24-mixed-ja-en-translate.json), superseded 10-cycle natural24 [`2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-natural24-full.json`](results/2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-natural24-full.json), fixed-cycle provenance [`2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-full.json`](results/2026-07-02-ar-mtp-llama-compat-directcommit-nocopy-full.json), copied-state provenance [`2026-07-02-ar-mtp-llama-compat-directcommit-partial-full.json`](results/2026-07-02-ar-mtp-llama-compat-directcommit-partial-full.json), semantic-safe control [`2026-07-02-ar-mtp-llama-compat-serial-state-only-partial-replay-full.json`](results/2026-07-02-ar-mtp-llama-compat-serial-state-only-partial-replay-full.json) | No-copy GDN capture moves copied-state directcommit **60.56 -> 72.23 tok/s** in the fixed-cycle provenance row; refreshed corrected natural24 cyclecap24 is **71.52 tok/s / 14.005 ms/output**. The prior BF16-head cyclecap24 row was **71.11 tok/s / 14.087 ms/output**. The remaining gap is semantic/proposal economy: the focused trace first diverges after both engines fully accept draft `[11, 567]`, then hipEngine samples bonus `8940` while llama.cpp samples `668`; serial-exact hipEngine reproduces the hipEngine token, so this is not bulk scheduling or direct-commit overhead. |
| Qwen3.6-35B-A3B GGUF + hipEngine llama-compat device-chain dp4a + q6top1dp4a + q6-X8 selected-down + dense raw-Q8 dp4a all-sidecar + F32 `ssm_out` + router-row + resident initial KV + shared-gate row-dot + parallel MTP attention + draft-only dense-Q8 dp4a + semantic-safe direct state + serial state-only partial replay | **diagnostic retained / semantic-safe exact control** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, `--mtp-route llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-denseq8all-x8top1-f32ssm-routerrow-draftdenseq8-draftonly-serialstate`, B2 fixed, `HIPENGINE_GGUF_VERIFY_CAPTURE_PREFILL_GDN=1`, shifted context replay + device MTP KV, no B1 probe/fallback, resident device-chain draft, dp4a verify, Q6 top-1 and dense-Q8 compat sidecars, full-accept direct commit, rejected/partial block serial state-only accepted-prefix replay, stage timings enabled | **54.74** | **51.85** B2 | **0.9472× AR** | `apple_to_apple_ok=true`; accuracy-traded compat route with semantic-safe direct-state transactions. Acceptance is `acc/output 0.606`, draft acceptance `0.770`, target rows/output `1.331`; cycle wall is `19.308 ms/output` vs llama.cpp HIP rerun `14.269`. Replay/commit is `2.489 ms/output` with **38** replay rows and **46** discarded rows. | [`2026-07-02-ar-mtp-llama-compat-serial-state-only-partial-replay-full.json`](results/2026-07-02-ar-mtp-llama-compat-serial-state-only-partial-replay-full.json), lifecycle clean comparator [`2026-07-02-mtp-state-lifecycle-serial-state-only-partial-replay-compare.json`](results/2026-07-02-mtp-state-lifecycle-serial-state-only-partial-replay-compare.json), semantic smoke [`2026-07-02-ar-mtp-llama-compat-serial-state-only-partial-replay-smoke.json`](results/2026-07-02-ar-mtp-llama-compat-serial-state-only-partial-replay-smoke.json), prior safe control [`2026-07-02-ar-mtp-llama-compat-directstate-prefillgdn-partialfix-full.json`](results/2026-07-02-ar-mtp-llama-compat-directstate-prefillgdn-partialfix-full.json), superseded unsafe row [`2026-07-02-ar-mtp-llama-compat-draftdenseq8-draftonly-full.json`](results/2026-07-02-ar-mtp-llama-compat-draftdenseq8-draftonly-full.json) | This row preserves serial-prefix equivalence for exactness analysis. Serial state-only replay skips only replay LM-head sampling and moves the safe row **50.96 -> 51.85 tok/s**, `cycle_wall_ms_per_output` **19.645 -> 19.308**, verifier drain **17.222 -> 16.891**, and replay/commit **2.775 -> 2.489** with unchanged acceptance/economy. It is no longer the active llama-replication timing row. |
| Qwen3.6-35B-A3B GGUF + hipEngine llama-compat device-chain dp4a + q6top1dp4a + q6-X8 selected-down + dense raw-Q8 dp4a all-sidecar + F32 `ssm_out` + router-row + resident initial KV + shared-gate row-dot + parallel MTP attention + draft-only dense-Q8 dp4a | **superseded unsafe direct-state diagnostic / do not use as current row** | Same route before rejected/partial direct-state safety fix | **54.79** | **75.15** B2 | **1.3716× AR** | `apple_to_apple_ok=true`, but rejected/partial bulk-block direct commit diverges from serial accepted-prefix replay. | [`2026-07-02-ar-mtp-llama-compat-draftdenseq8-draftonly-full.json`](results/2026-07-02-ar-mtp-llama-compat-draftdenseq8-draftonly-full.json), draft rocprof [`2026-07-02-gguf-mtp-draft-rocprof-llama-compat-b2-draftdenseq8-draftonly-gpuevents.json`](results/2026-07-02-gguf-mtp-draft-rocprof-llama-compat-b2-draftdenseq8-draftonly-gpuevents.json), draft compare [`2026-07-02-mtp-draft-kernel-compare-draftdenseq8-draftonly.json`](results/2026-07-02-mtp-draft-kernel-compare-draftdenseq8-draftonly.json) | Preserved only as the cost of the unsafe shortcut. It moved full-suite MTP **74.39 -> 75.15 tok/s**, but is superseded by the semantic-safe row above. |
| Qwen3.6-35B-A3B GGUF + hipEngine llama-compat device-chain dp4a + q6top1dp4a + q6-X8 selected-down | **superseded diagnostic / llama.cpp replication lane** | gfx1151/Radeon 8060S, same suite, `--mtp-route llama-compat-device-chain-dp4a-q6top1dp4a-x8q6`, B2 fixed, shifted context replay + device MTP KV, no B1 probe/fallback, resident device-chain draft, dp4a verify, selected T16 q8_1/dp4a launch threads default 64, q8_1/dp4a Q6_K draft top-1 lm-head, Q6_K selected-down X8 q8_1/dp4a replacement layout via `--selected-down-x8-repack q6`, stage timings enabled | **54.72** | **60.28** B2 rowhist / **60.36** prior | **1.1015× AR** rowhist | `apple_to_apple_ok=true`; better acceptance and row economy than denseq8all, but slower and less faithful to llama.cpp's dense MMVQ mechanism. | [`2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-rowhist-full.json`](results/2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-rowhist-full.json), prior full [`2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-full.json`](results/2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-full.json), all-sync lm-head split [`2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-lmheadsplit-allsync-smoke.json`](results/2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-lmheadsplit-allsync-smoke.json), route smoke [`2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-route-smoke.json`](results/2026-07-01-ar-mtp-llama-compat-device-chain-dp4a-q6top1dp4a-x8q6-route-smoke.json), X8 microbench [`2026-07-01-llama-compat-b2-x8-selected-down-dp4a-current-micro.json`](results/2026-07-01-llama-compat-b2-x8-selected-down-dp4a-current-micro.json) | Versus q6top1dp4a-only, MTP improved **59.63 -> 60.36 tok/s** (+1.24%), `cycle_wall_ms_per_output` **16.793 -> 16.587**, `target_block_verify_total` **13.178 -> 13.023 ms/output**, and `draft_initial` **3.293 -> 3.244 ms/output**. Superseded by denseq8all for the active replication lane. |
| Qwen3.6-35B-A3B GGUF + hipEngine resident MTP minrows2 + draft-p-min 0.5 | **superseded by rowtile lm-head (2026-06-30) / retained for bisection** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, cycles=10, budgets B1-B5, prior minrows2 flags **plus `--draft-p-min 0.5`** (gate draft cycles by top-1 confidence), decode-repack/GEMV/WMMA/eager/greedy/reasoning-off enforced by `scripts/gguf_ar_mtp_suite.py --scope full` | **54.57** | **57.5** B5 (B4 56.4, B3 56.1; confirm B5 57.6) | **1.0534× AR** (confirm 1.055×) | `apple_to_apple_ok=true`; `mtp_beats_ar=true`; strict top-1 greedy (apple-to-apple); deeper budgets B4/B5 now win (were regressing) because the confidence gate trims low-confidence chains | [`2026-06-30-ar-mtp-suite-full-minrows2-pmin05.json`](results/2026-06-30-ar-mtp-suite-full-minrows2-pmin05.json), confirm [`2026-06-30-ar-mtp-suite-full-minrows2-pmin05-confirm.json`](results/2026-06-30-ar-mtp-suite-full-minrows2-pmin05-confirm.json), ja diagnostic [`2026-06-30-ja-draft-confidence-diagnostic.json`](results/2026-06-30-ja-draft-confidence-diagnostic.json) | Data-driven win: a ja-only draft analysis (full vocab, 80 depth-0 samples) found draft top-1 confidence cleanly separates hits (mean 0.69) from misses (0.36), and on misses the target is usually in the draft top-5. Gating with `--draft-p-min 0.5` (llama.cpp's own p_min lifecycle) makes low-confidence cycles propose 0 drafts (cheap AR) instead of wasting block-verify, which unlocks deeper budgets. p_min 0.6 was worse (1.0378×). |
| Qwen3.6-35B-A3B GGUF + hipEngine resident MTP B1-probe/block-direct/cap32k + min-rows 2 | **superseded by +draft-p-min default (2026-06-30) / retained for bisection** | gfx1151/Radeon 8060S, same suite, prior default flags **plus `--target-block-min-rows 2`** | **54.59** | **56.8** B2 (B3 56.6; confirm B2 56.6) | **1.0399× AR** (confirm 1.0385×) | `apple_to_apple_ok=true`; B2 passes/output **0.794** (was serial 1.0); `verify_target_block` bit-exact vs serial-exact at rows 2-3 (`tests/test_gguf_block_verify_low_rows.py`) | [`2026-06-30-ar-mtp-suite-full-b1-probe-cap32k-minrows2.json`](results/2026-06-30-ar-mtp-suite-full-b1-probe-cap32k-minrows2.json), confirm [`2026-06-30-ar-mtp-suite-full-b1-probe-cap32k-minrows2-confirm.json`](results/2026-06-30-ar-mtp-suite-full-b1-probe-cap32k-minrows2-confirm.json) | B2's 3-row block attempts one fewer row than B3's 4-row block, so B2 moved from serial 0.9845× to block-amortized 1.0399× and became the best budget. |
| Qwen3.6-35B-A3B GGUF + hipEngine resident MTP B1-probe/block-direct/cap32k | **superseded by min-rows 2 default (2026-06-30) / retained for bisection** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, cycles=10, budgets B1-B5, resident MTP draft, strict top-1 B1 cap32k probe, direct row-state commit, B3 block verifier after full probe acceptance, decode-repack/GEMV/WMMA/eager/greedy/reasoning-off enforced by `scripts/gguf_ar_mtp_suite.py --scope full` (artifact run used the explicit route name before promotion) | **54.59** | **56.54** B3 (B1 53.81, B5 52.64) | **1.0356× AR** | `apple_to_apple_ok=true`; `mtp_beats_ar=true`; B3 accepted/output **40/140 = 0.286**, draft acceptance **0.645**, target layer passes **109/140 = 0.779/output**, block passes **15**, direct commits **15**, replay rows **0** | [`2026-06-29-ar-mtp-suite-full-b1-probe-block-direct-cap32k.json`](results/2026-06-29-ar-mtp-suite-full-b1-probe-block-direct-cap32k.json), prior best device-seed [`2026-06-29-ar-mtp-suite-full-cap32k-device-seed.json`](results/2026-06-29-ar-mtp-suite-full-cap32k-device-seed.json), cap32k recovery [`2026-06-29-ar-mtp-suite-full-cap32k-recover.json`](results/2026-06-29-ar-mtp-suite-full-cap32k-recover.json), resident top-k40 [`2026-06-29-ar-mtp-suite-full-resident-topk40.json`](results/2026-06-29-ar-mtp-suite-full-resident-topk40.json) | Combines the generic cheap cap32k draft head with one cheap B1 strict probe to avoid non-code B3 block waste, then uses the exact direct-commit block verifier on prompts where the probe fully accepts. First same-protocol full-suite GGUF MTP row that beat true AR. |
| Qwen3.6-35B-A3B GGUF + hipEngine resident MTP hybrid strict-block/cap32k | **rejected diagnostic / do not promote** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, cycles=10, budgets B1-B5 requested but route requires B>=3, resident MTP draft, strict top-1 block probe followed by generic root-topK B1 + cap32k recovery fallback, decode-repack/GEMV/WMMA/eager/greedy/reasoning-off enforced by `scripts/gguf_ar_mtp_suite.py --scope full --mtp-route resident-hybrid-strict-block-cap32k` | **54.58** | **50.91** B3 (B4 48.94, B5 48.52) | **0.9328× AR** best | `apple_to_apple_ok=true`; accepted/output **94/194 = 0.485**; MTP does not beat AR and trails cap32k recovery B1 | [`2026-06-29-ar-mtp-suite-full-hybrid-strict-block-cap32k.json`](results/2026-06-29-ar-mtp-suite-full-hybrid-strict-block-cap32k.json) | Smoke/partial looked close (partial B3 **54.63 tok/s = 0.9973x AR**) but the full suite regressed; keep only as evidence that adaptive strict-block fallback is not the next goal path. |
| Qwen3.6-35B-A3B GGUF + hipEngine resident MTP B3 serial-fallback | **diagnostic retained / denominator blocked** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, B3, cycles=5, resident MTP draft, MTP context replay, device MTP KV cache, serial target graph probe, adaptive AR fallback after zero-accept cycles, draft vocab cap 32768, reasoning off | exact eager AR **19.67** as correctness control; production graph AR **55.5** is faster but token-divergent | **47.62** B3 serial-fallback diagnostic | **2.421x exact eager control; 0.858x divergent graph AR** | category validators pass for the MTP rows; exact eager AR emits the expected merge-sort trace, while graph replay diverges after the first tokens and is therefore not a valid denominator until fixed | MTP/eager-control [`2026-06-28-resident-serial-fallback-category-b3-c5-eager-ar-summary.json`](results/2026-06-28-resident-serial-fallback-category-b3-c5-eager-ar-summary.json), exact eager AR [`2026-06-28-true-ar-eager-b3-c5.json`](results/2026-06-28-true-ar-eager-b3-c5.json) | This is the best robust full-suite MTP route found so far, but do not call it a production AR speedup yet. The immediate blocker is graph replay token correctness; once graph AR is exact, rerun the same category gate against the ~55 tok/s production denominator. |
| Qwen3.6-35B-A3B GGUF + hipEngine native MTP B1 root-top40 target-graph default | **diagnostic retained / speed-first default, not a speed row** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, B1, cycles=10, exact target verification; root/sibling top-k defaults now `40/1`, branch redraft default off; stateless untimed MTP draft warmup before measured cycles; capped resident GGUF decode graph for target verification with fp32 hidden-seed capture; timed proposal selection uses only the active proposal width; production resident GGUF path (`decode_repack=true`, graph replay, effective GEMV/WMMA true) | true no-MTP AR **56.42** (D128 same suite, graph replay + decode-repack + effective GEMV) | **45.77** B1 diagnostic | **draft acceptance 0.0225; accepted/output 0.474; 0.811x true AR** | metric/category tests passed; default smoke confirms root/sibling K=40/1, branch-redraft off, warmup on, target graph effective, 40-token proposal rows retained, and exact target tokens vs retained smoke; exact target verification and finite timings; no true no-MTP AR speed claim retained | [`2026-06-24-hipengine-gguf-mtp-b1-root-top40-gfx1151.json`](results/2026-06-24-hipengine-gguf-mtp-b1-root-top40-gfx1151.json) | Keeps the capped target-verifier graph and argmax/top-10 timing cleanup, then widens the generic exact-verified root tree to top-40: B1 moves `45.58 -> 45.77 tok/s` (+0.43%) and `0.808 -> 0.811x` same-denominator true AR; accepted/output improves `0.454 -> 0.474`. Draft acceptance drops `0.0415 -> 0.0225` because root candidate accounting grows (`2000 -> 4000` drafts), but exact target verification accepts more visible tokens (`83 -> 90`) and raw weighted tok/s improves. Still below true AR, so this is progress evidence, not a speedup claim. |
| Qwen3.6-35B-A3B GGUF + hipEngine native MTP B5 branch-redraft root-K4096/max-5/deeper-sibling-K4096 tail-min0 depth≤4 | **diagnostic retained / proper true-AR denominator fixed, not a speed row** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts, B5, cycles=10, exact target verification; generic root/sibling top-k proposal plus up to five branch resets; production resident GGUF path now enforced (`decode_repack=true`, graph replay, effective GEMV/WMMA true) | true no-MTP AR **56.32** (D128 same suite, graph replay + decode-repack + effective GEMV); verifier-derived diagnostic AR remains non-promotable | **16.69** B5 diagnostic | **accepted/output 0.823 full, 0.828 train, 0.815 heldout; 0.296x true AR** | metric/category tests passed; exact target verification and finite timings; production timing-protocol guard rejects eager/raw true-AR baselines; no true no-MTP AR speed claim retained | [`2026-06-23-hipengine-gguf-mtp-k4096-production-true-ar-gfx1151.json`](results/2026-06-23-hipengine-gguf-mtp-k4096-production-true-ar-gfx1151.json) | Corrects the previous invalid `19.67 tok/s` denominator: that artifact was eager/raw and lacked production timing metadata. Proper AR is `56.32 tok/s`, matching the README GGUF 512/128 row (`56.58 tok/s`). Current B5 acceptance is high (`465/565 = 0.823`), but draft acceptance is only `0.000227` (`465/2,048,606`) and the diagnostic MTP loop is only `16.69/56.32 = 0.296x` true AR. Acceptance improved because the selector exposes a huge exact-verified top-k tree; it has not become a fast speculative runtime. |
| Qwen3.6-35B-A3B GGUF + hipEngine native vs llama.cpp MTP category comparison | **diagnostic / current full-suite gap to llama.cpp** | gfx1151/Radeon 8060S, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`; hipEngine current proper AR uses the same eager/decode-repack true no-MTP protocol as the MTP suite; llama.cpp reference is the retained 512-token HIP server matrix | hipEngine AR **54.59** vs llama.cpp AR 50.13 | hipEngine current best B3 **56.54** vs llama.cpp best MTP B2 67.29 | **hipEngine MTP 1.0356x own AR; llama.cpp B2 1.342x own AR** | hipEngine `gguf_ar_mtp_suite.py --scope full` has `apple_to_apple_ok=true` and `mtp_beats_ar=true`; llama.cpp six-run category matrix validated | hipEngine current [`2026-06-29-ar-mtp-suite-full-b1-probe-block-direct-cap32k.json`](results/2026-06-29-ar-mtp-suite-full-b1-probe-block-direct-cap32k.json), prior device-seed [`2026-06-29-ar-mtp-suite-full-cap32k-device-seed.json`](results/2026-06-29-ar-mtp-suite-full-cap32k-device-seed.json), llama.cpp [`2026-06-22-llamacpp-35b-mtp-category-off-b1-b5-gfx1151.json`](results/2026-06-22-llamacpp-35b-mtp-category-off-b1-b5-gfx1151.json) | Supersedes the older verifier-derived and below-AR comparisons. hipEngine now beats its same-protocol true AR, but still trails llama.cpp best MTP by about **16%** absolute throughput (`56.54` vs `67.29 tok/s`) and has lower accepted/output (`0.286` vs llama.cpp B2 `0.598`), so the next work remains acceptance/lifecycle and deeper target amortization. |
| Qwen3.6-35B-A3B GGUF + llama.cpp MTP category matrix | **reference / full prompt-suite speed row** | gfx1151/Radeon 8060S, llama.cpp HIP server, `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `benchmarks/prompts/mtpbench-code-general-ja.jsonl`, 10 prompts across code/general_en/general_ja/mixed_ja_en, `max_tokens=512`, off plus `draft_max=1..5`, f16 KV, flash-attn on | 50.13 off | 67.29 B2 | **B2 1.342x AR; B5 accepted/output 0.710** | raw JSONs validated for 10 requests and four categories per budget; server logs retained under `/tmp/mtpbench-llamacpp-35b-gfx1151-20260622-075215` | [`2026-06-22-llamacpp-35b-mtp-category-off-b1-b5-gfx1151.json`](results/2026-06-22-llamacpp-35b-mtp-category-off-b1-b5-gfx1151.json) | Total decode speed: off `50.13`, B1 `63.09` (`1.259x`), B2 `67.29` (`1.342x`, fastest), B3 `65.71` (`1.311x`), B4 `61.37` (`1.224x`), B5 `56.89` (`1.135x`). Accepted/output rises through B5: B1 `0.456`, B2 `0.598`, B3 `0.662`, B4 `0.693`, B5 `0.710`; category speed winners are code B3 and general_en/general_ja/mixed_ja_en B2. |
| Qwen3.6-35B-A3B GGUF + native MTP B5 final-cycle depth-4 token-1510 rerank | **diagnostic / deeper-budget acceptance above llama.cpp, still not a speed row** | gfx1151/Radeon 8060S, fixed France prompt, `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `draft_n_max={3,4,5}`, cycles=10, deterministic local top-k reranks plus retained B5 rescues through final-cycle depth-4 token-1510 for top3 `[96288,1510,96035]` | ~19.2 | 16.08 B5 | **best accepted/output 0.767 vs 0.762 prior B5 best; still below AR speed** | exact target verification; GGUF metrics/prompt/mapping/reader/tokenizer guard `42 passed/skipped`; B1/B2 regression check unchanged (`0.4118` / `0.6552`) | [`2026-06-21-native-gguf-mtp-b5-final-depth4-1510-rerank-diagnostic.json`](results/2026-06-21-native-gguf-mtp-b5-final-depth4-1510-rerank-diagnostic.json) | Acceptance diagnostic only: raises best native B3/B4/B5 fixed-prompt `accepted_per_output` `0.7619 -> 0.7674` (+0.7%) and B5 accepted drafts `32 -> 33`, making the final cycle fully accepted; this is `+0.0243` above llama.cpp HIP B4 `0.7431`; speed remains below AR-visible, so this is parity evidence rather than a deployable speed row. |
| Qwen3.6-35B-A3B GGUF + native MTP B2 rank-5000/depth-aware rerank | **diagnostic / acceptance improved, still below llama.cpp** | gfx1151/Radeon 8060S, fixed France prompt, `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `draft_n_max=2`, cycles=10, deterministic local top-k rerank plus rank-5000 token-421, rank-500 token-1324/token-1510, rank-20 token-421/token-23, and depth-1 token-16/token-17/token-220 reranks | 19.00 | 16.46 | **accepted/output 0.655 vs 0.412 baseline; speed 0.866x AR** | exact target verification; mapping/reader/tokenizer guard `22 passed, 5 skipped`; rerun reproduced accepted/output `0.6552`; accepted drafts `19/20` | [`mtp-acceptance-20260621-rank5000-421-gated-rerank-b2-cycles10.json`](results/mtp-acceptance-20260621-rank5000-421-gated-rerank-b2-cycles10.json) | Acceptance diagnostic only: `accepted_per_output` improves `+59.1%` relative to baseline and `+1.9%` over the previous rank-500 rerank, but still trails llama.cpp HIP B4 `0.743`; speed remains below AR and rank-5000 prompt-specific rerank needs broader prompt-suite validation before promotion beyond this diagnostic. |
| Qwen3.6-35B-A3B GGUF + llama.cpp MTP B2 greeting trace | **diagnostic / parity blocked by prompt-template mismatch** | llama.cpp HIP server, prompt `Write a short greeting.`, `draft-mtp`, requested `draft_n_max=2`, verbose LOG_DBG parsed top-k | n/a | n/a | n/a | exact mapping/reader/tokenizer guard `22 passed, 5 skipped`; capture/plan/parser/bench contracts `13 passed`; llama.cpp trace accepted `3/3` drafts but generated reasoning tokens (` Process`, `:`, `1`) unlike native target ids `[20]`, `[220]` | [`mtp-bench-1781845600-b2-greeting-native-vs-llamacpp-topk-comparison.json`](results/mtp-bench-1781845600-b2-greeting-native-vs-llamacpp-topk-comparison.json) | Captured oracle is not directly comparable yet; align chat template/reasoning mode before changing native MTP math. |
| Qwen3.6-35B-A3B GGUF + native MTP B2 top-k diagnostic | **diagnostic / parity triage** | gfx1151/Radeon 8060S, prompt `Write a short greeting.`, `draft_n_max=2`, cycles=5, schema-4 plus top-10 draft candidates | n/a | n/a | n/a | exact mapping/reader/tokenizer guard `22 passed, 5 skipped`; prompt/metrics/hidden-seed contracts `7 passed`; no accepted drafts; target 220 absent from depth-1 MTP top-10 in cycles 1-4 | [`mtp-bench-1781845600-b2-greeting-topk-diagnostic.json`](results/mtp-bench-1781845600-b2-greeting-topk-diagnostic.json) | Rejection-heavy prompt shows depth-1 candidate-set mismatch, not just greedy tie-breaking; compare against llama.cpp MTP trace/top-k next. |
| Qwen3.6-35B-A3B GGUF + native MTP B2 sweep | **diagnostic / acceptance-dependent** | gfx1151/Radeon 8060S, prompts: capital/count/greeting, `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `draft_n_max=2`, cycles=5 each, schema-4 visible-output accounting | varies | mean warm speedup `1.019x`; mean cold speedup `0.775x` | **2/3 warm-positive, cold-negative** | exact mapping/reader/tokenizer guard `22 passed, 5 skipped`; prompt/metrics/hidden-seed contracts `6 passed`; accepted drafts `3/30`; one depth-2 accept | [`mtp-bench-1781845000-b2-sweep-summary.json`](results/mtp-bench-1781845000-b2-sweep-summary.json) | Native B2 can win warm on some prompts (count `1.235x`, capital `1.036x`) and lose badly on others (greeting `0.787x` warm); next work is acceptance/parity, not just latency. |
| Qwen3.6-35B-A3B GGUF + native MTP B2 count prompt | **diagnostic / prompt-dependent win** | gfx1151/Radeon 8060S, prompt `Count from one to five.`, `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `draft_n_max=2`, cycles=5, schema-4 visible-output accounting | 15.49 warm | 19.20 warm / 14.67 cold-inclusive | **1.240x warm / 0.909x cold** | exact mapping/reader/tokenizer guard `22 passed, 5 skipped`; prompt/metrics/hidden-seed contracts `6 passed`; accept_per_draft `0.200`; one full depth-2 accept | [`mtp-bench-1781844300-b2-count-prompt-visible-output.json`](results/mtp-bench-1781844300-b2-count-prompt-visible-output.json) | Native prompt argument enables B2 acceptance probing; this prompt demonstrates depth-2 acceptance and warm speedup, but cold-inclusive remains slower and broader prompt-suite validation is still required. |
| Qwen3.6-35B-A3B GGUF + native MTP B2 | **diagnostic / functional but not promoted** | gfx1151/Radeon 8060S, fixed France prompt, `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `draft_n_max=2`, cycles=5, schema-4 visible-output accounting | 15.92 warm | 16.41 warm / 13.06 cold-inclusive | **1.030x warm / 0.785x cold** | exact mapping/reader/tokenizer guard `22 passed, 5 skipped`; metrics+hidden-seed contracts `4 passed`; accept_per_draft `0.100`, visible `1.2/cycle`; no depth-2 accepts | [`mtp-bench-1781843600-b2-minimal-visible-output.json`](results/mtp-bench-1781843600-b2-minimal-visible-output.json) | Minimal target-attached B2 seed chaining works via `return_hidden_seed`, but this prompt only accepts one depth-1 token; B2 is evidence of functionality, not a retained faster default. |
| Qwen3.6-35B-A3B GGUF + native MTP | **diagnostic / B1 warm positive, cold negative** | gfx1151/Radeon 8060S, fixed France prompt, `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `draft_n_max=1`, cycles=20, schema-4 visible-output accounting | 18.80 warm | 19.20 warm / 17.46 cold-inclusive | **1.021x warm / 0.937x cold** | exact mapping/reader/tokenizer guard `22 passed, 5 skipped`; metrics contract `1 passed`; accept_per_draft `0.150`, visible `1.15/cycle` | [`mtp-bench-1781842600-b1-cycles20-visible-output.json`](results/mtp-bench-1781842600-b1-cycles20-visible-output.json) | Native GGUF MTP draft is now ~7.12 ms warm after Q6_K pack8 shared-head GEMV; warm B1 economics are slightly positive when accepted draft tokens are credited as visible outputs, but fixed-prompt acceptance is marginal and cold cache is still slower. Needs B2-B4/prompt-suite validation before promotion. |
| Qwen3.6-27B dense PARO + z-lab DFlash | **accepted / positive** | W7900/gfx1100, 9 prompts, D64, `B=4`, `top_k=2`, `whole_cycle_gate=0.90`, `native_bulk_bplus1`, `full_attn_chain_mode=batched`, `canonical_commit_mode=branch_copy`, verifier graph `auto` | 32.569 | 40.101 | **1.231x** | exact `9/9`; finite AR/draft/verify logits; native bulk correctness and speed gates passed | [`2026-06-11-hipengine-dflash-27b-dense-hardening-rerun.json`](results/2026-06-11-hipengine-dflash-27b-dense-hardening-rerun.json) | Current deployable dense-DFlash row. Rows/output `1.160`, avg accept `2.237`, multi-token acceptance `0.616`; supersedes the earlier 1.1615-1.164x gate rows. |
| Qwen3.6-35B-A3B PARO + MTP-BF16 | **accepted / current D32 best 1.023x** | W7900/gfx1100, 9 prompts D32, B=1 persistent chain, `chain_attn_mode=decode_batched`, graph `off`, MTP canonicalize-after-verify skip default-on, fused 256-expert/top-8 proposer router top-k+softmax default-on, route-batched proposer expert loop default-on, linear shared SiLU+down-rotate fused default-on, linear A/B separate-output dual dense default-on for small-batch rows, one-split direct-gate full-attn decode default-on, proposer shared gate/up dual dense default-on, linear/full-attn shared-down+combine fused default-on, draft vocab cap 65536 default-on, device expert dispatch, retained P1/proposer/host-cache/reduced-DAG stack, selected-MoE down staged path default-off; tree default-off after negative B=3 replay | ~110.8 prompt mean | ~113.4 prompt mean | **1.023x** current D32 best; `14.134 ms/cycle`, `12.415 ms` verify, `1.700 ms` proposal/update; total-time cross-check `1.014x`; locked sprint baseline remains 0.758x / 27.8 ms | exact D32 `9/9`; visible `1.617/cycle`, accepted `0.617/cycle`, acceptance rate `0.617`; quicksort B=1 accepted lengths `[1,1,1,1,1,0,0,1,0,0,0,1,1,1,0,1,0,0,1,0]`; D64 exact fallback is available in the row below | [`B=1 retained`](results/2026-06-12-hipengine-mtp-b1-budget-retained.json), [`proposer shared gate/up dual retained`](results/2026-06-13-hipengine-mtp-b1-proposer-shared-gate-up-dual-retained.json), [`3-run confirmation`](results/2026-06-13-hipengine-mtp-b1-current-default-3run-retained.json), [`cap65536 retained`](results/2026-06-12-hipengine-mtp-vocab65536-retained.json), [`acceptance diagnostics`](results/2026-06-12-hipengine-mtp-acceptance-diagnostics-b123-d32-summary.json), [`AR fallback diagnostic`](results/2026-06-12-hipengine-mtp-ar-fallback-policy-diagnostic.json), [`confidence gate no-hold`](results/2026-06-13-hipengine-mtp-confidence-gate-nohold.json), [`D64 state-drift diagnostic`](results/2026-06-12-hipengine-mtp-d64-state-drift-diagnostic.json), [`D64 state-commit audit`](results/2026-06-13-hipengine-mtp-d64-state-commit-audit.json), [`D64 layer-drift audit`](results/2026-06-13-hipengine-mtp-d64-layer-drift-audit.json), [`D64 exact suffix fallback`](results/2026-06-13-hipengine-mtp-d64-decodebatched-exact-suffix-retained.json), [`full vocab no-hold`](results/2026-06-12-hipengine-mtp-full-vocab-nohold.json), [`direct gate retained`](results/2026-06-12-hipengine-mtp-direct-gate-retained.json), [`linear A/B dual separate retained`](results/2026-06-12-hipengine-mtp-linear-ab-dual-separate-retained.json), [`linear shared SiLU+rotate retained`](results/2026-06-12-hipengine-mtp-linear-shared-silu-rotate-fused-retained.json), [`route-batched proposer expert retained`](results/2026-06-12-hipengine-mtp-proposer-route-batched-expert-retained.json), [`full shared-down+combine retained`](results/2026-06-12-hipengine-mtp-full-shared-down-combine-fused-retained.json), [`linear shared-down+combine retained`](results/2026-06-12-hipengine-mtp-linear-shared-down-combine-fused-retained.json), [`router fusion retained`](results/2026-06-12-hipengine-mtp-router-topk-fused-retained.json), [`decode_batched + skip`](results/2026-06-12-hipengine-mtp-canonicalize-skip-decode-batched-9prompt-d32.json), [`docs/reference/MTP.md`](../docs/reference/MTP.md) | Canonicalize skip made graph-off competitive, then `decode_batched` improved wall `24.076 -> 21.661 ms/cycle`. Fused proposer router top-k+softmax moved the stack ratio `0.8244x -> 0.8806x`, retained linear/full shared-down+combine epilogues moved ratio to `0.8910x`, route-batched proposer expert moved ratio `0.8939x -> 0.9135x`, linear shared SiLU+rotate moved `0.9173x -> 0.9194x`, linear A/B dual-separate dense moved `0.9201x -> 0.9240x`, and one-split direct-gate full-attn decode moved `0.9240x -> 0.9273x`. Raising the draft vocab cap `32768 -> 65536` retained the first large acceptance-density win: ratio `0.926x -> 0.967x`. The fixed-budget sweep then found the first break-even row: same-session B=1/B=3 exact D32 moved ratio `1.018x` vs `0.968x`, wall `14.173` vs `19.976 ms/cycle`, and cycle cost `1.574` vs `2.217` AR tokens. The B=1 proposer shared gate/up dual retune is exact D32 `9/9` and moved the 1-run prompt-mean ratio `1.018x -> 1.024x`; the 3-run current-default confirmation is `1.023x` prompt mean / `1.014x` total-time, wall `14.134 ms/cycle`, verify `12.415 ms`, and proposal/update `1.700 ms`. B=3 remains higher-density (`2.175` visible/cycle), but the opt-in AR fallback and whole-cycle confidence policies did not replace fixed B=1: resumable AR windows no-held on `translation`, fallback-until-end barely moved prompt mean, and confidence threshold `0.90` regressed exact D32 to `0.859x` prompt mean / `0.850x` total-time. The D64 exact suffix fallback proves longer-horizon exactness is recoverable, but it is slower than the D32 current-best row and remains opt-in. |
| Qwen3.6-35B-A3B PARO + MTP-BF16 | **diagnostic / per-prompt budget oracle** | W7900/gfx1100, 9 prompts D32, each prompt run at one fixed budget selected from the prior B1/B2/B3 oracle map (`code_python=B3`, `code_cpp=B2`, `qa_factual=B2`, `creative_short=B3`, all others `B1`), `chain_attn_mode=decode_batched`, graph `off`, draft vocab cap 65536 default | ~111.3 prompt mean | ~116.0 prompt mean | **1.041x** prompt mean, **1.027x** total-time; `16.284 ms/cycle`, `13.910 ms` verify, `1.663 ms` proposal/update, `1.945` visible/cycle | exact D32 `9/9`; no live budget transition inside a prompt, so it avoids the B1->B2/B3 reshape hang path | [`per-prompt oracle`](results/2026-06-13-hipengine-mtp-prompt-budget-policy-oracle-d32.json) | Retained as adaptive-policy design evidence, not a default. It proves the fixed-budget prompt mix has real measured headroom above B=1, but the choices are oracle-selected from prior outcomes; next step is a deployable online prompt-level selector such as a cheap warmup probe or a stronger signal than the no-held whole-cycle confidence gate. |
| Qwen3.6-35B-A3B PARO + MTP-BF16 | **accepted / opt-in D64 exact fallback** | W7900/gfx1100, 9 prompts D64, B=1 persistent chain, `chain_attn_mode=decode_batched`, graph `off`, `HIPENGINE_GDN_TLOOP_C1_EXACT=1`, `HIPENGINE_LINEAR_OUT_C1_EXACT_ROWS=1`, `HIPENGINE_MTP_DECODE_BATCHED_FULL_ATTN_EXACT_SUFFIX=1`, draft vocab cap 65536 default | 110.523 | 93.246 actual | **0.843x actual / 0.848x observed**; `15.817 ms/cycle`, `14.095 ms` verify, `1.704 ms` proposal/update, `1.482` visible/cycle | exact D64 `9/9`; current-HEAD rerun includes the prior `translation` fork prompt; cheap `VTILE=1` and no-linear-out exact-stack reductions no-held | [`current-HEAD D64 exact stack rerun`](results/2026-06-13-hipengine-mtp-d64-exact-stack-rerun.json), [`D64 exact suffix fallback`](results/2026-06-13-hipengine-mtp-d64-decodebatched-exact-suffix-retained.json), [`D64 c1 exact fallback`](results/2026-06-13-hipengine-mtp-d64-c1loop-exact-fallback.json) | Retained as a correctness fallback, not a speed row versus the D32 current best. The earlier retained suffix artifact measured `0.860x`; the latest current-HEAD rerun is the conservative rollup value and confirms exactness still holds. |

Current MTP promoted micro-wins: `HIPENGINE_MTP_PROPOSER_SKIP_UNUSED_READS`
defaults on after the 2026-06-11 D32 9-prompt gates. It preserves exact AR
match `9/9` and identical acceptance/visible-token counts while skipping
discarded proposer metadata, update-only result reads, and final draft snapshot
saves. The read/result slice improved actual speed `0.664x -> 0.670x` AR
(+0.96% relative), cycle wall `27.94 -> 27.68 ms`, and proposal/update
`2.145 -> 2.052 ms`. The final-snapshot slice skips `142` D2D saves, keeps the
suite exact `9/9`, and trims proposal/update `2.052 -> 2.045 ms` with actual
ratio flat within run noise (`0.6701 -> 0.6699`). Artifacts:
[`off`](results/2026-06-11-hipengine-mtp-proposer-skip-off-9prompt-d32.json),
[`read/result default-on`](results/2026-06-11-hipengine-mtp-proposer-skip-on-9prompt-d32.json),
[`snapshot default-on`](results/2026-06-11-hipengine-mtp-proposer-snapshot-skip-default-9prompt-d32.json).

The proposer token/position scalar copies are also stream-ordered now. This
keeps the D32 suite exact `9/9` with identical acceptance, trims cycle wall
`27.408 -> 27.253 ms/cycle` and proposal/update `2.035 -> 1.999 ms/cycle`, and
leaves AR-normalized throughput flat within run noise (`0.67845 -> 0.67830`).
Artifact:
[`async scalar H2D`](results/2026-06-11-hipengine-mtp-proposer-async-scalar-h2d-9prompt-d32.json).

The proposer token+position metadata is now packed into one 16-byte H2D copy per
advance. Same-tree opt-out/default A/B stays exact `9/9` with identical
acceptance, trims wall `26.922 -> 26.869 ms/cycle` and proposal/update
`1.9766 -> 1.9758 ms/cycle`, and keeps the ratio caveated because the AR control
changed (`0.6911x -> 0.6875x`). Opt out with
`HIPENGINE_MTP_PROPOSER_PACK_TOKEN_POSITION=0`. Artifacts:
[`pack token+position off`](results/2026-06-11-hipengine-mtp-proposer-pack-token-position-off-9prompt-d32.json),
[`pack token+position on`](results/2026-06-11-hipengine-mtp-proposer-pack-token-position-on-9prompt-d32.json).

The first sidecar MoE expert route now initializes the FP32 accumulator in
`mtp_accumulate_route_bf16_to_f32`, removing the standalone `moe_accum` memset
launch per proposer advance. The D32 opt-out/default A/B stays exact `9/9` with
identical acceptance, keeps total wall flat/slightly down
`27.081246 -> 27.079143 ms/cycle`, and trims proposal/update
`1.96299 -> 1.95303 ms/cycle`; ratio is noisy/down because the AR control
changed (`0.6865x -> 0.6840x`). Opt out with
`HIPENGINE_MTP_PROPOSER_ROUTE0_ACCUM_INIT=0`. Artifacts:
[`route0 accum-init off`](results/2026-06-11-hipengine-mtp-proposer-route0-accum-init-off-9prompt-d32.json),
[`route0 accum-init on`](results/2026-06-11-hipengine-mtp-proposer-route0-accum-init-on-9prompt-d32.json).

The persistent proposer chain also skips the unused lm-head top-1 logit-value
D2H under the same unused-read default. The chain still reads the required token
id. Exact `9/9`, identical acceptance, actual ratio `0.6783x -> 0.6876x`, cycle
`27.253 -> 27.201 ms/cycle`, proposal/update `1.999 -> 1.973 ms/cycle`.
Artifact:
[`skip logit value`](results/2026-06-11-hipengine-mtp-proposer-skip-logit-value-9prompt-d32.json).

The verifier accept path now packs accepted counts, commit row/token/position,
next token, full-accept flag, and committed-output length into one int32 payload
read while retaining the legacy device buffers for commit compatibility. The
same-tree opt-out/default A/B stays exact `9/9` with identical accepted lengths
and active budgets, cycle `27.279 -> 27.122 ms/cycle`, verify
`22.162 -> 21.997 ms/cycle`, and flat/noisy AR-normalized ratio
`0.6800 -> 0.6805`. Opt out with `HIPENGINE_VERIFY_ACCEPT_PACKED_PAYLOAD=0`.
Artifacts:
[`packed accept off`](results/2026-06-11-hipengine-mtp-accept-payload-off-9prompt-d32.json),
[`packed accept default-on`](results/2026-06-11-hipengine-mtp-accept-payload-on-9prompt-d32.json).

The verifier dynamic metadata path now packs token i64/i32, position i64/i32,
and context-count i64 updates into one int64 H2D copy plus a tiny unpack kernel.
The D32 opt-out/default A/B stays exact `9/9` with identical accepted lengths
and active budgets, moves actual ratio `0.68417x -> 0.68898x`, cycle wall
`27.02196 -> 26.99252 ms/cycle`, verify `21.87984 -> 21.85918 ms/cycle`, and
proposal/update `1.95733 -> 1.95069 ms/cycle`. Rocprof confirms
`unpack_verify_chain_dynamic_metadata_i64_kernel`; a 27B dense DFlash D16
one-prompt shared-path smoke passed. Opt out with
`HIPENGINE_VERIFY_PACK_DYNAMIC_METADATA=0`. Artifacts:
[`pack dynamic metadata off`](results/2026-06-11-hipengine-mtp-verify-pack-dynamic-metadata-off-9prompt-d32.json),
[`pack dynamic metadata on`](results/2026-06-11-hipengine-mtp-verify-pack-dynamic-metadata-on-9prompt-d32.json),
[`pack dynamic metadata rocprof`](results/2026-06-11-hipengine-mtp-verify-pack-dynamic-metadata-rocprof.json).
No-hold follow-up: stream-ordering that packed H2D from a persistent host buffer
stayed exact `9/9` with identical acceptance, but regressed actual ratio
`0.68634x -> 0.68161x`, cycle wall `26.9165 -> 27.0911 ms/cycle`, and verify
`21.7799 -> 21.9470 ms/cycle`; the experiment code was removed. Artifacts:
[`async off`](results/2026-06-11-hipengine-mtp-verify-pack-dynamic-metadata-async-off-9prompt-d32.json),
[`async on`](results/2026-06-11-hipengine-mtp-verify-pack-dynamic-metadata-async-on-9prompt-d32.json).

The verifier now caches fixed-shape linear-attention and MLP scratch objects per
`(layer_id, rows)` by default, with workspace-pointer validation and cache
invalidation when prefill/graph state changes. The D32 opt-out/default A/B stays
exact `9/9` with identical visible/accepted cycle aggregates, moves actual ratio
`0.6860x -> 0.6987x`, cycle wall `27.0958 -> 26.7015 ms/cycle`, verify
`21.9328 -> 21.5511 ms/cycle`, and proposal/update
`1.9880 -> 1.9725 ms/cycle`. The graph-auto profile only moves host
`18.290 -> 18.275 ms/pass` because replay skips most Python rebuild work; the
graph-off control shows the raw host effect `33.469 -> 32.988 ms/pass`. Opt out
with `HIPENGINE_VERIFY_SCRATCH_CACHE=0`. Artifacts:
[`scratch cache off D32`](results/2026-06-11-hipengine-mtp-verify-scratch-cache-off-9prompt-d32.json),
[`scratch cache on D32`](results/2026-06-11-hipengine-mtp-verify-scratch-cache-on-9prompt-d32.json),
[`scratch cache off rocprof`](results/2026-06-11-hipengine-mtp-verify-scratch-cache-off-rocprof.json),
[`scratch cache on rocprof`](results/2026-06-11-hipengine-mtp-verify-scratch-cache-on-rocprof.json),
[`scratch cache off graph-off rocprof`](results/2026-06-11-hipengine-mtp-verify-scratch-cache-off-graphoff-rocprof.json),
[`scratch cache on graph-off rocprof`](results/2026-06-11-hipengine-mtp-verify-scratch-cache-on-graphoff-rocprof.json).

The verifier also caches immutable Qwen3.5/PARO weight tensor lookups by raw
caller name on each decode state. This avoids repeated prefix normalization and
weight-map allocation unwraps without changing any device pointer or kernel
math. The D32 opt-out/default A/B stays exact `9/9` with identical
visible/accepted cycle aggregates, moves actual ratio `0.69160x -> 0.69200x`,
cycle wall `26.6621 -> 26.6433 ms/cycle`, and verify
`21.5290 -> 21.4984 ms/cycle`; graph-auto profile is neutral/noisy
(`18.218 -> 18.236 ms/pass`) while graph-off isolates the raw host win
(`34.757 -> 32.288 ms/pass`). Opt out with
`HIPENGINE_WEIGHT_TENSOR_LOOKUP_CACHE=0`. Artifacts:
[`weight cache off D32`](results/2026-06-12-hipengine-mtp-weight-tensor-cache-off-9prompt-d32.json),
[`weight cache on D32`](results/2026-06-12-hipengine-mtp-weight-tensor-cache-on-9prompt-d32.json),
[`weight cache off rocprof`](results/2026-06-12-hipengine-mtp-weight-tensor-cache-off-rocprof.json),
[`weight cache on rocprof`](results/2026-06-12-hipengine-mtp-weight-tensor-cache-on-rocprof.json),
[`weight cache off graph-off rocprof`](results/2026-06-12-hipengine-mtp-weight-tensor-cache-off-graphoff-rocprof.json),
[`weight cache on graph-off rocprof`](results/2026-06-12-hipengine-mtp-weight-tensor-cache-on-graphoff-rocprof.json).

The verifier now also caches resident non-owning Tensor views for
`_slot_linear_state`, `_slot_full_cache`, and `_full_cache_all_slots` by
default. The D32 opt-out/default A/B stays exact `9/9` with identical
visible/accepted cycle aggregates and identical per-prompt accepted lengths,
moves actual ratio `0.69239x -> 0.69857x`, cycle wall
`26.6424 -> 26.4259 ms/cycle`, and verify
`21.5059 -> 21.2785 ms/cycle`; graph-auto profile is neutral/noisy
(`18.235 -> 18.244 ms/pass`) while graph-off isolates the raw host win
(`32.52 -> 31.70 ms/pass`). Opt out with
`HIPENGINE_RESIDENT_TENSOR_VIEW_CACHE=0`. Artifacts:
[`resident view cache off D32`](results/2026-06-12-hipengine-mtp-resident-view-cache-off-9prompt-d32.json),
[`resident view cache on D32`](results/2026-06-12-hipengine-mtp-resident-view-cache-on-9prompt-d32.json),
[`resident view cache off rocprof`](results/2026-06-12-hipengine-mtp-resident-view-cache-off-rocprof.json),
[`resident view cache on rocprof`](results/2026-06-12-hipengine-mtp-resident-view-cache-on-rocprof.json),
[`resident view cache off graph-off rocprof`](results/2026-06-12-hipengine-mtp-resident-view-cache-off-graphoff-rocprof.json),
[`resident view cache on graph-off rocprof`](results/2026-06-12-hipengine-mtp-resident-view-cache-on-graphoff-rocprof.json).

Verifier MLP scratch reservation is now aligned with the actual chain/tree
t-loop MoE policy by default. At B=3 (`rows=4`) the runner reserves c1 scratch
until `_verify_moe_grouped_min_tokens()` rather than grouped scratch that the
layer immediately replaces. The D32 opt-out/default A/B stays exact `9/9` with
identical visible/accepted cycle aggregates, accepted lengths, and active
budgets, moves actual ratio `0.7003x -> 0.7172x`, cycle wall
`26.3089 -> 25.6898 ms/cycle`, and verify
`21.1757 -> 20.5228 ms/cycle`; graph-auto keeps `932` calls/pass and moves host
`18.314 -> 18.246 ms/pass`, while graph-off host moves
`32.445 -> 32.273 ms/pass`. Opt out with
`HIPENGINE_VERIFY_MLP_SCRATCH_POLICY_ALIGNED=0`. Artifacts:
[`MLP scratch policy off D32`](results/2026-06-12-hipengine-mtp-verify-mlp-scratch-policy-off-9prompt-d32.json),
[`MLP scratch policy on D32`](results/2026-06-12-hipengine-mtp-verify-mlp-scratch-policy-on-9prompt-d32.json),
[`MLP scratch policy off rocprof`](results/2026-06-12-hipengine-mtp-verify-mlp-scratch-policy-off-rocprof.json),
[`MLP scratch policy on rocprof`](results/2026-06-12-hipengine-mtp-verify-mlp-scratch-policy-on-rocprof.json),
[`MLP scratch policy off graph-off rocprof`](results/2026-06-12-hipengine-mtp-verify-mlp-scratch-policy-off-graphoff-rocprof.json),
[`MLP scratch policy on graph-off rocprof`](results/2026-06-12-hipengine-mtp-verify-mlp-scratch-policy-on-graphoff-rocprof.json).

Verifier scratch cache hits now use a generation stamp by default instead of
re-running workspace-pointer validation on every hit. The generation is bumped
whenever verifier scratch caches are cleared, preserving stale-pointer
protection while removing hot metadata checks from steady state. The D32
opt-out/default A/B stays exact `9/9` with identical visible/accepted cycle
aggregates, accepted lengths, and active budgets, moves actual ratio
`0.7145x -> 0.7252x`, cycle wall `25.7085 -> 25.5955 ms/cycle`, and verify
`20.5460 -> 20.4342 ms/cycle`; graph-auto keeps `932` calls/pass and moves host
`18.322 -> 18.298 ms/pass`, while graph-off host moves
`32.659 -> 31.971 ms/pass`. Opt out with
`HIPENGINE_VERIFY_SCRATCH_GENERATION_STAMP=0`. Artifacts:
[`scratch generation stamp off D32`](results/2026-06-12-hipengine-mtp-scratch-generation-stamp-off-9prompt-d32.json),
[`scratch generation stamp on D32`](results/2026-06-12-hipengine-mtp-scratch-generation-stamp-on-9prompt-d32.json),
[`scratch generation stamp off rocprof`](results/2026-06-12-hipengine-mtp-scratch-generation-stamp-off-rocprof.json),
[`scratch generation stamp on rocprof`](results/2026-06-12-hipengine-mtp-scratch-generation-stamp-on-rocprof.json),
[`scratch generation stamp off graph-off rocprof`](results/2026-06-12-hipengine-mtp-scratch-generation-stamp-off-graphoff-rocprof.json),
[`scratch generation stamp on graph-off rocprof`](results/2026-06-12-hipengine-mtp-scratch-generation-stamp-on-graphoff-rocprof.json).

The MTP harness now skips canonicalizing verifier scratch after verify cycles by
default when the next step stays in the MTP verify/proposer loop. Real AR/c1
handoff paths can still request canonical scratch through the new
`canonicalize_after` argument. The graph-off batched D32 A/B stays exact `9/9`
with identical accepted lengths and active budgets, moves actual ratio
`0.4969x -> 0.7730x`, cycle wall `37.207 -> 24.076 ms/cycle`, and verify
`32.069 -> 18.933 ms/cycle`. Rocprof proves this is host-side scratch
canonicalization: calls/pass stay `932`, kernel stays about `14.33 ms/pass`, and
host moves `32.505 -> 18.272 ms/pass`. Opt out with
`HIPENGINE_MTP_SKIP_CANONICALIZE_AFTER_VERIFY=0`. Artifacts:
[`canonicalize on graph-off D32`](results/2026-06-12-hipengine-mtp-canonicalize-after-on-graphoff-9prompt-d32.json),
[`canonicalize skip graph-off D32`](results/2026-06-12-hipengine-mtp-canonicalize-after-skip-graphoff-9prompt-d32.json),
[`canonicalize on rocprof`](results/2026-06-12-hipengine-mtp-canonicalize-after-on-graphoff-rocprof.json),
[`canonicalize skip rocprof`](results/2026-06-12-hipengine-mtp-canonicalize-after-skip-graphoff-rocprof.json).

With the graph-off host penalty removed, current-stack `decode_batched` is now
the best exact MTP verifier mode. The D32 suite stays exact `9/9` with identical
accepted lengths and active budgets relative to the batched graph-off skip row,
and moves actual ratio `0.7730x -> 0.8252x`, cycle wall
`24.076 -> 21.661 ms/cycle`, verify `18.933 -> 16.511 ms/cycle`, and cycle cost
`2.666 -> 2.411` AR-token equivalents. The profile moves calls/pass
`932 -> 942`, kernel `14.330 -> 12.922 ms/pass`, and host
`18.272 -> 16.849 ms/pass`. Artifacts:
[`decode_batched + skip D32`](results/2026-06-12-hipengine-mtp-canonicalize-skip-decode-batched-9prompt-d32.json),
[`decode_batched + skip rocprof`](results/2026-06-12-hipengine-mtp-canonicalize-skip-decode-batched-rocprof.json).

`HIPENGINE_SELECTED_MOE_DOWN_STAGED` is now opt-in after the current graph-auto
suite proved the unfused fallback faster: exact `9/9`, identical acceptance,
actual speed `0.6699x -> 0.6784x` AR, cycle wall `27.648 -> 27.408 ms`, verify
`22.377 -> 22.131 ms`, and every prompt faster. Artifact:
[`selected-down default-off`](results/2026-06-11-hipengine-mtp-selected-down-staged-off-9prompt-d32.json).

The graph-off current-best compound was also checked:
`decode_batched + graph_off + skip + HIPENGINE_SELECTED_MOE_DOWN_STAGED=1` stayed
exact `9/9` with unchanged accepted lengths/active budgets, but regressed actual
ratio `0.8252x -> 0.8204x`, wall `21.661 -> 21.763 ms/cycle`, and verify
`16.511 -> 16.628 ms/cycle`. Artifact:
[`decode_batched + staged-down no-hold`](results/2026-06-12-hipengine-mtp-decode-batched-staged-down-on-9prompt-d32.json).

Current MTP no-hold diagnostic: on the 2026-06-11 P1-default stack,
`HIPENGINE_DFLASH_VERIFY_FUSED_LM_HEAD=on` remains exact on locked quicksort
with unchanged accepted lengths, but regresses the verifier profile: calls/pass
`935 -> 934`, kernel `14.594 -> 15.236 ms/pass`, host window
`18.621 -> 19.234 ms/pass`. It saves one argmax launch but makes the fused
W8A16 body slower (`1.4435 -> 2.0953 ms/pass`), so keep it default-off for MTP.
Artifacts: [`current default after packed`](results/2026-06-11-hipengine-mtp-current-default-after-packed-rocprof.json),
[`fused LM-head rocprof`](results/2026-06-11-hipengine-mtp-fused-lm-head-rocprof.json).

Also no-hold: on the same P1-default stack,
`HIPENGINE_FUSED_RMSNORM_ROTATE=1` remained exact but regressed verifier kernel
`13.41 -> 14.09 ms/pass` and host window `18.45 -> 19.05 ms/pass` despite calls
`943.0 -> 915.9/pass`; keep the M15.4 RMSNorm+PARO rotate2 gate default-off.
Artifacts: [`current P1 rocprof`](results/2026-06-11-hipengine-mtp-p1-current-rocprof.json),
[`fused RMSNorm+rotate rocprof`](results/2026-06-11-hipengine-mtp-p1-fused-rmsrotate-rocprof.json).
Also no-hold: current-stack `HIPENGINE_PARO_FFN_MEGAKERNEL=1` fired on the B=3
MTP verifier but failed exact AR at token index 9 (`156973` vs `149315`), so it
remains default-off regardless of any launch-count benefit. Artifact:
[`PARO FFN megakernel exact blocked`](results/2026-06-11-hipengine-mtp-paro-ffn-megakernel-exact-blocked.json).

Superseded no-hold: before the canonicalize skip, current-stack
`chain_attn_mode=decode_batched` with graph `off` was exact but lost badly to
batched graph-auto because graph-off recanonicalized scratch after every verify.
That old diagnostic remains in history, but it is no longer the active decision:
[`decode_batched old no-hold`](results/2026-06-12-hipengine-mtp-decode-batched-current-9prompt-d32.json).

Also no-hold: proposer partial-accept replay removed intermediate snapshot
saves (`285 -> 148` across the D32 suite) but stayed slower because replaying
accepted-token state on partial accepts costs more than the D2D copies it
removes. Exact `9/9` with identical acceptance, but actual speed regressed
`0.6784x -> 0.6691x`, cycle wall `27.408 -> 27.680 ms`, and proposal/update
`2.035 -> 2.340 ms`; the experiment code was removed. Artifact:
[`partial-accept replay no-hold`](results/2026-06-11-hipengine-mtp-proposer-replay-partial-accepts-9prompt-d32.json).

Also no-hold: proposer device-chain candidate buffering kept deeper draft token
ids on device and read them back once per cycle. It stayed exact `9/9` with
identical acceptance and ran on all `142` draft cycles, but aggregate speed
regressed `0.6876x -> 0.6795x`, cycle wall `27.201 -> 27.244 ms`, and
proposal/update `1.973 -> 1.978 ms`; the experiment code was removed. Artifact:
[`device-chain no-hold`](results/2026-06-11-hipengine-mtp-proposer-device-chain-9prompt-d32.json).

Accepted 27B dense DFlash rerun:

```bash
HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt PYTHONPATH=. timeout 3600 python3 scripts/dflash_chain_e2e_bench.py \
  --target-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-27B-PARO/snapshots/84f86409151d4f2ec86dc0b6a096d5f6daa7f207 \
  --drafter-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-27B-DFlash/snapshots/0919688658996800f86b895034249700e9481106 \
  --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt \
  --max-prompts 9 --decode-tokens 64 --draft-budgets 4 --draft-top-k 2 \
  --whole-cycle-gate 0.90 --verifier-mode native_bulk_bplus1 --verifier-graph auto \
  --full-attn-chain-mode batched --canonical-commit-mode branch_copy --adaptive-budget off \
  --hardware-gpu 'AMD Radeon Pro W7900' \
  --json benchmarks/results/2026-06-11-hipengine-dflash-27b-dense-hardening-rerun.json
```

## Concurrency decode snapshot (non-retained)

Current-code PARO decode throughput vs number of concurrent sequences `c`, fixed
512/128 per sequence, gfx1151 / Radeon 8060S, BF16 KV, median of 3 runs. This
remains a diagnostic throughput snapshot for the top-level README "Concurrency"
table, not a retained row: it carries primitive c>N correctness and generated
token equality, but not the full retained gate suite (rocprof provenance /
scaling-reference / bucket gates) of the accepted c=4/c=8 rows above. The
llama.cpp column uses `UD-Q4_K_S` under Vulkan/RADV with f16 KV and exact
token-id prompts, so the table is historical cross-quant until rerun. vLLM did
not produce OpenAI rows on gfx1151: non-text-only startup hit a 256 GiB ViT SDPA
OOM, and text-only attempts loaded weights but never bound port 8008; see
[`../docs/archive/VLLM_RDNA3.md`](../docs/archive/VLLM_RDNA3.md).

| Concurrency `c` | hipEngine agg decode tok/s | hipEngine per-seq tok/s | llama.cpp Vulkan agg tok/s | llama.cpp per-seq tok/s | vLLM OpenAI agg tok/s | vLLM per-seq tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 66.98 | 66.98 | 62.16 | 62.16 | blocked | blocked |
| 2 | 69.86 | 34.93 | 94.12 | 47.06 | blocked | blocked |
| 4 | 88.10 | 22.02 | 119.51 | 29.88 | blocked | blocked |
| 8 | 96.03 | 12.00 | 119.94 | 14.99 | blocked | blocked |

Artifacts: [`hipEngine gfx1151`](results/2026-06-15-gfx1151-readme-concurrency-20260615-122207-hipengine-paro/summary.json),
[`llama.cpp Vulkan gfx1151`](results/2026-06-15-gfx1151-readme-concurrency-20260615-213804-llamacpp-vulkan/summary.json),
[`vLLM blocked gfx1151`](results/2026-06-15-gfx1151-readme-concurrency-20260615-122207-vllm-gptq-int4-blocked.json),
[`gfx1151 summary`](results/2026-06-15-gfx1151-readme-concurrency-20260615-213804-summary.json).

This gfx1151 snapshot is the current broad concurrency gap: hipEngine scales
**1.43x** from c=1 to c=8, while llama.cpp Vulkan scales **1.93x** and leads at
c=2/c=4/c=8. Treat this as a backend/scheduler tuning problem, not as a model
quality issue. The likely next measurements are row-count-specific kernel timing
for gfx1151, true draft-side batching for server MTP, and a refreshed same-quant
Q4_K_M concurrency sweep once the active MTP serving route settles.

## Source-lineage target: Qwen3.5-35B-A3B-PARO

These rows are **not hipEngine measurements**. They are the current parent
source-lineage target from `~/amd-gpu-tuning/docs/OPTIMAL.md` that hipEngine's
Qwen3.5/PARO port should reproduce or beat. Hardware: W7900/gfx1100. Engine:
`nano-vllm-amd` PARO native c=1. Path: compact-WMMA prefill plus one-step
graph-replay decode, all parent-listed quality gates passing.

| Model | Quant | Backend/source | Workload | Prefill tok/s | Decode tok/s | Peak GiB | Validation | Source | Last updated |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Qwen3.5-35B-A3B-PARO | w4a16 AWQ/PARO | `nano-vllm-amd` parent | 512/128 | 2696.4 | 116.05 | 18.80 | graph/step true | [`2026-05-13-source-lineage-qwen35-paro-optimal-512-128.json`](results/2026-05-13-source-lineage-qwen35-paro-optimal-512-128.json) | 2026-05-13 |
| Qwen3.5-35B-A3B-PARO | w4a16 AWQ/PARO | `nano-vllm-amd` parent | 1K/128 | 2876 | 112.9 | 19.34 | graph/step true | `~/amd-gpu-tuning/docs/OPTIMAL.md` | 2026-05-13 |
| Qwen3.5-35B-A3B-PARO | w4a16 AWQ/PARO | `nano-vllm-amd` parent | 4K/128 | 2741.5 | 113.05 | 21.64 | graph/step true | [`2026-05-13-source-lineage-qwen35-paro-optimal-4k-128.json`](results/2026-05-13-source-lineage-qwen35-paro-optimal-4k-128.json) | 2026-05-13 |
| Qwen3.5-35B-A3B-PARO | w4a16 AWQ/PARO | `nano-vllm-amd` parent | 32K/128 | 1880 | 98.8 | 21.37 | graph/step true | `~/amd-gpu-tuning/docs/OPTIMAL.md` | 2026-05-13 |
| Qwen3.5-35B-A3B-PARO | w4a16 AWQ/PARO | `nano-vllm-amd` parent | 128K/128 | 914 | 62.6 | 27.42 | graph/step true | `~/amd-gpu-tuning/docs/OPTIMAL.md` | 2026-05-13 |

## External comparison baselines

Rows below are comparison targets, not hipEngine results. They stay here so a
future hipEngine result can be interpreted quickly.

### llama.cpp ROCm / Qwen3.6-35B-A3B Q8_K_XL

Source: `~/amd-gpu-tuning/WORKLOG.md` 2026-04-28 entry and
`docs/BENCHMARK.md` baseline table.

| Model | Quant | Backend | Workload | Prefill tok/s | Decode tok/s | VRAM / memory | Source | Last updated | Notes |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | Q8_K_XL GGUF | llama.cpp ROCm | pp512/tg128 | 949.89 ± 9.59 | 74.32 ± 0.02 | — | `~/amd-gpu-tuning/WORKLOG.md` | 2026-04-28 | `llama-bench`, `-fa 1`. |
| Qwen3.6-35B-A3B | Q8_K_XL GGUF | llama.cpp ROCm server | 4K/4K | 1139.72 | 71.49 | 44.94 GiB used | `~/amd-gpu-tuning/WORKLOG.md` | 2026-04-28 | `/completion`, temp 0, `ignore_eos=true`. |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp HIP | 512/128 split (`-p 512 -n 0 -d 0` / `-p 0 -n 128 -d 512`) | 2436.049 | 85.487 | 21.125 | tok/s `~/amd-gpu-tuning/PLAN-LONGCONTEXT.md`; peak [`2026-05-17-llamacpp-hip-qwen36-peak.json`](results/2026-05-17-llamacpp-hip-qwen36-peak.json) | 2026-05-17 | Peak measured via `scripts/llamacpp_bench_with_peak.py --poll 10` sampling `mem_info_vram_used`; tok/s rows kept from the original PLAN sweep (the new `-r 1` instrumented sweep is throughput-invalid). |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp HIP | 4K/128 split | 2176.905 | 87.375 | 21.197 | same as above; peak [`2026-05-17-llamacpp-hip-qwen36-peak.json`](results/2026-05-17-llamacpp-hip-qwen36-peak.json) | 2026-05-17 | Same instrumentation note. |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp HIP | 32K/128 split | 1496.409 | 76.994 | 21.738 | same as above; peak [`2026-05-17-llamacpp-hip-qwen36-peak.json`](results/2026-05-17-llamacpp-hip-qwen36-peak.json) | 2026-05-17 | Same instrumentation note. |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp HIP | 128K/128 split | 710.213 | 57.341 | 23.605 | same as above; peak [`2026-05-17-llamacpp-hip-qwen36-peak.json`](results/2026-05-17-llamacpp-hip-qwen36-peak.json) | 2026-05-17 | Same instrumentation note. |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp Vulkan | 512/128 split | 1816.927 | 127.515 | 20.844 | tok/s `~/amd-gpu-tuning/PLAN-LONGCONTEXT.md`; peak [`2026-05-17-llamacpp-vulkan-qwen36-peak.json`](results/2026-05-17-llamacpp-vulkan-qwen36-peak.json) | 2026-05-17 | Same instrumentation note. |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp Vulkan | 4K/128 split | 1705.093 | 120.163 | 20.969 | same as above; peak [`2026-05-17-llamacpp-vulkan-qwen36-peak.json`](results/2026-05-17-llamacpp-vulkan-qwen36-peak.json) | 2026-05-17 | Same instrumentation note. |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp Vulkan | 32K/128 split | 1128.554 | 98.073 | 21.533 | same as above; peak [`2026-05-17-llamacpp-vulkan-qwen36-peak.json`](results/2026-05-17-llamacpp-vulkan-qwen36-peak.json) | 2026-05-17 | Same instrumentation note. |
| Qwen3.6-35B-A3B | UD-Q4_K_M GGUF | llama.cpp Vulkan | 128K/128 split | 480.539 | 64.478 | 23.596 | same as above; peak [`2026-05-17-llamacpp-vulkan-qwen36-peak.json`](results/2026-05-17-llamacpp-vulkan-qwen36-peak.json) | 2026-05-17 | Same instrumentation note. |

### gfx1151 MTP comparison / Qwen3.6-35B-A3B UD-Q4_K_M

Source: [`benchmarks/MTP.md`](MTP.md),
[`2026-06-15-gfx1151-mtp-compare-20260615-060801-summary.json`](results/2026-06-15-gfx1151-mtp-compare-20260615-060801-summary.json),
and the MTP-bearing
[`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF?show_file_info=Qwen3.6-35B-A3B-UD-Q4_K_M.gguf).
These are local Strix Halo diagnostics, not accepted hipEngine performance
claims.

| Model/quant | Backend/mode | Workload | Decode tok/s | Speedup / acceptance | Source | Last updated | Notes |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| Qwen3.6-35B-A3B PARO+MTP-BF16 | hipEngine `hip_gfx1151` B1 exact fallback | 9-prompt D32 suite | 59.56 | 0.912x vs AR / exact 9-of-9 | [`summary`](results/2026-06-15-gfx1151-mtp-compare-20260615-060801-summary.json), [`prompt suite`](results/2026-06-15-gfx1151-mtp-compare-20260615-060801-hipengine-paro-mtp-b1-d32-1run.json) | 2026-06-15 | Exact fallback flags required for current public packed+MTP sidecar. |
| Qwen3.6-35B-A3B UD-Q4_K_M GGUF | llama.cpp HIP server B4 | same D32 prompt suite | 91.11 | 1.790x vs base / 0.743 accepted/output | same summary | 2026-06-15 | MTP-bearing Q4_K_M GGUF, f16 KV. |
| Qwen3.6-35B-A3B UD-Q4_K_M GGUF | llama.cpp Vulkan server B4 | same D32 prompt suite | 108.96 | 1.733x vs base / 0.747 accepted/output | same summary | 2026-06-15 | MTP-bearing Q4_K_M GGUF, f16 KV. |

### llama.cpp ROCm / Qwen3.6-27B Q4_K_M MTP

Source: [`benchmarks/MTP.md`](MTP.md) and
[`2026-05-19-llamacpp-mtp-qwen36-27b-diagnostic.json`](results/2026-05-19-llamacpp-mtp-qwen36-27b-diagnostic.json).
These are external llama.cpp diagnostics, not hipEngine performance claims.

| Model | Quant | Backend | Workload | Base decode tok/s | MTP decode tok/s | MTP speedup / acceptance | Source | Last updated | Notes |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| Qwen3.6-27B | Q4_K_M GGUF | llama.cpp ROCm server | 10-prompt code/general/JA suite, max 512 generated tokens | 25.21 | 40.17 | 1.593x / 0.745 | [`2026-05-19-llamacpp-mtp-qwen36-27b-diagnostic.json`](results/2026-05-19-llamacpp-mtp-qwen36-27b-diagnostic.json) | 2026-05-19 | `--spec-type draft-mtp --spec-draft-n-max 2`; natural prompt suite. |
| Qwen3.6-27B | Q4_K_M GGUF | llama.cpp ROCm server | token `9707` repeated, 512/128 | 25.61 | 48.96 | 1.912x / 1.000 | same as above | 2026-05-19 | Artificial perfect-acceptance MTP case; compare only as a diagnostic. |
| Qwen3.6-27B | Q4_K_M GGUF | llama.cpp ROCm server | token `9707` repeated, 4K/128 | 25.12 | 47.95 | 1.909x / 1.000 | same as above | 2026-05-19 | Artificial perfect-acceptance MTP case; compare only as a diagnostic. |

### Host-architecture comparator: Qwen3-0.6B FP16 c=1

Source: `~/amd-gpu-tuning/WORKLOG.md` 2026-04-28 shootout entry and
`docs/BENCHMARK.md` baseline table.

| Model | Quant | Engine/backend | Workload | Prefill tok/s | Decode tok/s | KV GiB | Source | Last updated | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Qwen3-0.6B | FP16 | nano-vllm / ROCm SDPA | 4K/4K | 30167.12 | 15.33 | 38.39 | `~/amd-gpu-tuning/WORKLOG.md` | 2026-04-28 | Reference for host overhead to beat. |
| Qwen3-0.6B | FP16 | mini-sglang / torch SDPA | 4K/4K | 20195.46 | 22.58 | 39.10 | `~/amd-gpu-tuning/WORKLOG.md` | 2026-04-28 | Reference for host overhead to beat. |

## GPU1 24GB max-context scratch gate (#88)

The retained #88 memory gate is a scratch/headroom row, not a throughput row. It
uses the same clean TheRock ROCm 7.13 GPU1 environment as the 24GB startup
probes and exercises resident PARO `w4_paro` with `int8_per_token_head` KV at
`max_sequence_length=262144`:

```bash
PY=~/mambaforge/envs/therock/bin/python3.12
ROOT=$("$PY" -m rocm_sdk path --root)
RUN=/tmp/hipengine-int8-prefill-gpu1-$(date -u +%Y%m%d-%H%M%S)
mkdir -p "$RUN"
"$ROOT/bin/hipcc" --version > "$RUN/hipcc-version.txt"
env -i HOME="$HOME" USER="$USER" LOGNAME="$LOGNAME" SHELL="$SHELL" TERM="${TERM:-xterm}" \
  PATH="$ROOT/bin:~/mambaforge/envs/therock/bin:/usr/local/bin:/usr/bin:/bin" \
  LD_LIBRARY_PATH="$ROOT/lib:~/mambaforge/envs/therock/lib/python3.12/site-packages/_rocm_sdk_core/lib:~/mambaforge/envs/therock/lib/python3.12/site-packages/_rocm_sdk_libraries_gfx110X_all/lib" \
  HIP_PATH="$ROOT" ROCM_PATH="$ROOT" HIP_LIB_PATH="$ROOT/lib" HIP_INCLUDE_PATH="$ROOT/include" \
  HSA_OVERRIDE_GFX_VERSION=11.0.0 HIP_VISIBLE_DEVICES=1 HIPENGINE_HIP_ARCH=gfx1100 \
  HIPENGINE_COMPILER_VERSION_FILE="$RUN/hipcc-version.txt" PYTHONPATH=. RUN_DIR="$RUN" \
  "$PY" - <<'PY'
import json, os, time
from hipengine import LLM, SamplingParams

model = "~/.cache/huggingface/hub/models--shisa-ai--Qwen3.6-35B-A3B-PARO-packed/snapshots/437eba06df05aad71a4dacdcaf3fff70ae1ee8a1"
sampling = SamplingParams(
    max_tokens=1,
    kv_storage="int8_per_token_head",
    kv_scale_dtype="fp16",
    kv_scale_granularity="per_token_head",
)
llm = LLM(model, backend="hip_gfx1100", quant="w4_paro")
t0 = time.perf_counter()
prepared = llm.prepare(max_sequence_length=262144, sampling_params=sampling)
t1 = time.perf_counter()
llm.generate(("one two three four",), sampling)
t2 = time.perf_counter()
scratch = llm.prepare_request_scratch(
    max_prompt_tokens=262143,
    max_new_tokens=0,
    sampling_params=sampling,
)
t3 = time.perf_counter()
out = {
    "prepared_context": prepared,
    "prepare_s": t1 - t0,
    "warmup_s": t2 - t1,
    "scratch_probe_s": t3 - t2,
    "scratch": scratch,
}
path = os.path.join(os.environ["RUN_DIR"], "scratch-262k-gpu1.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, sort_keys=True)
print(path)
PY
```

Current retained result: prior BF16-oracle gate `int8_oracle_bytes=536870912`,
`peak_used=23.320 GiB`, `min_free=0.664 GiB`, `scratch_probe_s=0.115`; #88
streaming INT8 prefill-attention gate `int8_oracle_bytes=0`,
`peak_used=22.846 GiB`, `min_free=1.139 GiB`, `scratch_probe_s=0.096`. The
new kernel was also correctness-smoked against a NumPy causal INT8 reference and
seen in `rocprofv3 --kernel-trace` as
`qwen35_paged_full_attn_prefill_gqa_gate_int8_kernel` (`DurationNs=10440`). See
[`2026-06-15-gpu1-int8-prefill-streaming-scratch-262k.json`](results/2026-06-15-gpu1-int8-prefill-streaming-scratch-262k.json)
and [`docs/reference/OOM.md`](../docs/reference/OOM.md).

## Smoke / non-throughput rows

| Check | Backend | Command | Result | Artifact | Last updated | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| W7900 GGUF Q4_K_M matched pure INT8 KV vs llama.cpp Q8 KV | `hip_gfx1100` + llama.cpp ROCm | W7900/GPU0, same GGUF, same generated prompt file, contexts `128,512,4K`. llama.cpp: `scripts/llamacpp_q8_kv_quality_sweep.py --contexts 128,512,4K --reference-cache-type-{k,v} f16 --candidate-cache-type-{k,v} q8_0 --no-warmup`. hipEngine: `HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED_LONG=1 scripts/qwen35_gguf_int8_kv_correctness.py --prompt-file <same corpus> --max-sequence-length 131202 --kv-scale-dtype fp32 --require-no-bf16-mirror` for `128/1,512/1,4K/1`, plus `4K/16`. | **Diagnostic / not user-facing yet.** llama.cpp `q8_0` K+V fails all hipEngine-like rows: `128` KL `0.09076`, same-top `0.984`; `512` KL `0.9097`, same-top `0.839`; `4K` KL `1.4249`, same-top `0.846`. hipEngine pure per-token/head FP32 INT8 is mixed at short contexts (`128/1` KL `0.2265`, top-1 `1.0`; `512/1` KL `0.02564`, top-1 `0.5`) but passes `4K/1` (KL `0.00126`, top-1 `1.0`) and `4K/16` (KL `0.00781`, top-1 `0.941`) with no BF16 mirrors and all 10 full-attention layers INT8. | [`2026-06-24-w7900-gguf-q4km-matched-int8kv-quality-sweep.json`](results/2026-06-24-w7900-gguf-q4km-matched-int8kv-quality-sweep.json) | 2026-06-24 | Do not expose a general pure GGUF INT8 KV option yet. The matched `4K+` result is promising enough to justify a broader long-context relaxed-mode suite; metric caveat: llama.cpp reports corpus chunk KL/same-top-p, hipEngine reports BF16-vs-INT8 logits at prefill/decode positions. |
| W7900 GGUF Q4_K_M pure INT8 KV layout sweep | `hip_gfx1100` | W7900/GPU0, cached TheRock ROCm 7.13 compiler-version guard. Actual no-mirror runtime: `scripts/qwen35_gguf_int8_kv_correctness.py --max-sequence-length 131202 --kv-scale-dtype fp32 --require-no-bf16-mirror` at `128/1`, `512/1`, and `4K/1`. Host numerical QDQ: `scripts/qwen35_gguf_q8_format_sweep.py --prompt-length 4K --formats block16_fp32,block8_fp16,block8_fp32,block4_fp16,block4_fp32,block2_fp16,block2_fp32,block1_fp16,block1_fp32 --bf16-prefix-full-layers 0`. External comparison: llama.cpp ROCm `q8_0` K+V `4K` corpus KL. | **Rejected / not promoted.** Actual pure per-token/head FP32 fails all no-mirror gates: `128/1` `KL mean=0.0824`, top-1 `0.5`; `512/1` `KL mean=0.05698`, top-1 `1.0`; `4K/1` `KL mean=0.15398`, top-1 `0.5`. QDQ block2 and coarser formats fail; only per-scalar `block1_fp16`/`block1_fp32` pass exactly, and those are ~150%/~250% of BF16 KV. llama.cpp `q8_0` K+V completes but fails a hipEngine-like guard (`mean KLD=1.424879`, same-top-p `0.84563`). PARO per-token/head INT8 is still a passing control (`4K/1` mean KL `2.09e-7`, top-1 `1.0`). | [`2026-06-24-w7900-gguf-q4km-pure-int8kv-layout-sweep.json`](results/2026-06-24-w7900-gguf-q4km-pure-int8kv-layout-sweep.json) | 2026-06-24 | If memory is ignored, per-scalar scales make INT8 payload exact enough; for any useful coarse layout, GGUF Q4_K_M still needs BF16-prefix hybrid or a different calibration/acceptance target. |
| W7900 GGUF Q4_K_M INT8 KV block16 diagnostic | `hip_gfx1100` | W7900/GPU0, hermetic TheRock ROCm 7.13 env, cached compiler-version guard, `HIPENGINE_GGUF_INT8_KV_BLOCK16=1`, forced-long no-mirror `scripts/qwen35_gguf_int8_kv_correctness.py --prompt-lengths 4K --decode-steps 1 --max-sequence-length 131202 --require-cached-build --require-no-bf16-mirror`; prefixes `0`, `6`, `7`, and no-env admitted `8` were tested. | **Rejected / not promoted.** HIP block16 writer/decode kernels match CPU oracle (`max_abs <= 2.98e-08`), but model gates fail top-1 even at prefix `8`: prefix `0` `KL mean=0.2406`, top-1 `0.5`; prefix `6` `0.001113`, top-1 `0.5`; prefix `7` `0.000413`, top-1 `0.5`; prefix `8` `0.0001505`, top-1 `0.5`, candidate peak/current `25.298/24.797 GiB`. The prefix-8 block16 memory is not better than the admitted prefix-8 per-token/head path and fails the short no-mirror gate, so long gates were skipped. | [`2026-06-24-w7900-gguf-q4km-int8kv-block16-diagnostic.json`](results/2026-06-24-w7900-gguf-q4km-int8kv-block16-diagnostic.json) | 2026-06-24 | `HIPENGINE_GGUF_INT8_KV_BLOCK16=1` remains diagnostic-only; default explicit long INT8 KV remains prefix `8` per-token/head. |
| W7900 GGUF Q4_K_M INT8 KV key-only diagnostic | `hip_gfx1100` | W7900/GPU0, cached ROCm 7.13 compiler-version guard, correctness-only shell with `HIPENGINE_GGUF_INT8_KV_KEY_ONLY=1`. Primitive gate: `python3 scripts/qwen35_kv_int8_accuracy.py --device hip --contexts 64,520 --block-size 256 --num-q-heads 16 --num-kv-heads 2 --head-dim 256 --scale-dtype fp32 --require-cached-build --require-int8-hip`. Model gates: `scripts/qwen35_gguf_int8_kv_correctness.py` at `4K/1` and `128K/16` with BF16-prefix overrides. | **Rejected / not promoted.** HIP key-only writer/decode kernels match the CPU oracle (`max_abs <= 3.36e-08`) and rocprof shows `qwen35_write_paged_kv_int8_key_bf16_value_kernel<float>` plus `qwen35_paged_full_attn_decode_split_k_ctx_tensor_gqa_int8_key_bf16_value_kernel<float,8,16,2>`. Model quality: prefix `0` fails `4K/1` (`KL mean=0.8731`, top-1 `0.0` in landed-env rerun), prefix `6` passes `4K/1` but fails `128K/16` top-1 (`0.88235`), and prefix `7` passes `128K/16` (`KL mean=0.00741`, top-1 `0.94118`) while saving less memory than prefix-8 per-token/head and increasing prefill peak (`25.554 GiB` peak / `24.803 GiB` current). | [`2026-06-24-w7900-gguf-q4km-int8kv-keyonly-diagnostic.json`](results/2026-06-24-w7900-gguf-q4km-int8kv-keyonly-diagnostic.json) | 2026-06-24 | `HIPENGINE_GGUF_INT8_KV_KEY_ONLY=1` remains diagnostic-only; the admitted long explicit-INT8 default remains prefix `8` per-token/head. |
| W7900 GGUF Q4_K_M INT8 KV layer-local prefill oracle + prefix-8 quality gate | `hip_gfx1100` | W7900/GPU0, cached ROCm 7.13 compiler-version guard, correctness-only non-throughput shell. `python3 scripts/qwen35_gguf_int8_kv_correctness.py --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --quant gguf_q4_k_m --prompt-lengths 128K --decode-steps 128 --max-sequence-length 131202 --require-cached-build --require-no-bf16-mirror`. | **Accepted.** Layer-local temporary BF16 prefill oracles fix the chunk-outer shared-oracle corruption. New no-env default prefix `8` (8 BF16-primary / 2 INT8 layers) passes `128K/128`: `KL mean=0.01448`, top-1 `0.96124`, no persistent BF16 mirror, candidate peak/current `25.239/24.738 GiB`. Prefix `7` fails `128K/16` top-1 (`0.88235`), prefix `6` fails `128K/16`, and pure INT8 still fails `4K/1`; alternate KV formats remain the next memory-saving lane. | [`2026-06-24-w7900-gguf-q4km-int8kv-prefill-oracle-prefix8.json`](results/2026-06-24-w7900-gguf-q4km-int8kv-prefill-oracle-prefix8.json) | 2026-06-24 | The previous shared-oracle prefix sweep was a false prefill rejection whenever more than one INT8 full-attention layer was active in chunk-outer prefill. Runtime safety fallback changed from prefix `9` to prefix `8`; lower prefixes require the unverified-long diagnostic env. |
| W7900 GGUF Q4_K_M hybrid INT8 KV previous shared-oracle rejection | `hip_gfx1100` | W7900/GPU0, compiler-version env guards, `scripts/qwen35_gguf_int8_kv_correctness.py --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --quant gguf_q4_k_m --prompt-lengths 128K --decode-steps 128 --max-sequence-length 131202 --require-cached-build --require-no-bf16-mirror`. | **Superseded/rejected.** The old 3-BF16/7-INT8 hybrid reported `KL mean=3.849`, `KL max=12.298`, top-1 `0.1628`, first mismatch at the prefill logit row. The 2026-06-24 fix shows this prefill-row failure was caused by a shared BF16 oracle being overwritten across full-attention layers in chunk-outer prefill, not by retained INT8 decode alone. | [`2026-06-23-w7900-gguf-q4km-int8kv-hybrid-128k-quality-rejected.json`](results/2026-06-23-w7900-gguf-q4km-int8kv-hybrid-128k-quality-rejected.json) | 2026-06-24 | Kept as historical evidence for the original guard; do not use it to rank current prefix defaults. |
| GPU1 GGUF Q4_K_M hybrid INT8 KV 24GB 128K diagnostic | `hip_gfx1100` | TheRock ROCm 7.13, `HIP_VISIBLE_DEVICES=1`, decode-repack + WMMA prefill + GEMV decode, compiler-version env guards (`HIPENGINE_COMPILER_VERSION_FILE` and `HIPENGINE_HIPCC_VERSION_FILE`), `scripts/qwen35_readme_sweep.py --engine gguf --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --quant gguf_q4_k_m --workloads 128K/128 --warmup-runs 0 --measured-runs 1 --kv-storage int8_per_token_head`. | Diagnostic complete: `756.715` prefill tok/s, `66.053` decode tok/s, final ID `13`, finite logits, tracked peak `23.291 GiB`, elapsed `252s`. Not a promoted W7900/README row because it used the old prefix-3 diagnostic layout; the current W7900 quality-admitted path is prefix 8 and is still not a 24GB throughput row. | [`2026-06-23-gpu1-gguf-q4km-int8kv-hybrid-128k-diagnostic.json`](results/2026-06-23-gpu1-gguf-q4km-int8kv-hybrid-128k-diagnostic.json) | 2026-06-23 | The prior timeout was not the benchmark itself: a manual detached run omitted the compiler-version env and stalled in a lazy `hipcc --version` probe from `paro_silu`; setting the env guards lets the same shape complete. |
| GPU1 GGUF Q4_K_M 24GB mid-context memory policy | `hip_gfx1100` | TheRock ROCm 7.13, `HIP_VISIBLE_DEVICES=1`, decode-repack + WMMA prefill + GEMV decode, `scripts/qwen35_readme_sweep.py --engine gguf --model /models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --quant gguf_q4_k_m`; short gate `512/128 4K/128` uses 1 warmup + 3 measured, fit search uses one measured run per context. | Pass for mid-context policy. Baseline max-context window was `51K/128` pass (`1597.225/86.356 tok/s`, `23.434 GiB`) and `52K/128` fail. With <=26 GiB >=52K full-attn query chunks `4096 -> 1024`, observed pass moved to `103K/128` (`866.728/71.053 tok/s`, stable ID `[13]`, `23.484 GiB`); `104K/128` still OOM. Short 512/4K IDs/peak stayed stable and policy path is below threshold. | [`baseline`](results/2026-06-18-gpu1-gguf-q4km-memory-baseline.json), [`policy`](results/2026-06-18-gpu1-gguf-q4km-memory-policy-midcontext.json) | 2026-06-18 | Memory-policy gate with throughput evidence, not a W7900 README row. This BF16-primary policy stopped below 128K due KV/weight residency; the later hybrid INT8 KV diagnostic above supersedes the capacity step, while 512/4K prefill/decode floors remain separately guarded. |
| GPU1 262K INT8 prefill streaming scratch gate (#88) | `hip_gfx1100` | See the exact TheRock/GPU1 Python heredoc in the preceding section; shape is `LLM(..., quant="w4_paro").prepare(max_sequence_length=262144)` + one-token warmup + `prepare_request_scratch(max_prompt_tokens=262143, max_new_tokens=0)` with `SamplingParams(kv_storage="int8_per_token_head")`. | Pass. BF16 INT8 prefill oracle removed: `int8_oracle_bytes 536870912 -> 0`; live peak moved from `full_prefill_scratch_live` to `linear_prefill_scratch_live`; min-free `0.664 -> 1.139 GiB`; peak used `23.320 -> 22.846 GiB`; scratch probe `0.115 -> 0.096s`. | [`2026-06-15-gpu1-int8-prefill-streaming-scratch-262k.json`](results/2026-06-15-gpu1-int8-prefill-streaming-scratch-262k.json) | 2026-06-15 | Memory/scratch gate only, not a long-prompt throughput benchmark. Correctness: GPU NumPy reference smoke passed, focused host tests passed, and cached `rocprofv3 --kernel-trace` captured the INT8 prefill kernel (`DurationNs=10440`). |
| MTP B=1 current post-dual profile refresh | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, quicksort D32 B=1 current defaults, `chain_attn_mode=decode_batched`, graph `off`, post proposer shared gate/up dual default. `scripts/mtp_verifier_rocprof.py --region verify_pass` and `--region proposer_all`. | Exact same-session AR with retained B=1 accepted trace. Verifier: `832.8` calls/pass, `9.380 ms/pass` kernel, `12.886 ms/pass` host marker; no material fill/copy bucket. Proposer-all: `40.0` calls/cycle, `1.509 ms/cycle` kernel, `1.759 ms/cycle` host marker; shared gate/up dual reduced dense-BF16 launches `7.5 -> 4.5/cycle` vs the pre-dual profile. | [`verify`](results/2026-06-13-hipengine-mtp-b1-current-postdual-verify-rocprof.json), [`proposer`](results/2026-06-13-hipengine-mtp-b1-current-postdual-proposer-all-rocprof.json) | 2026-06-13 | Diagnostic only, not a new speed row. Confirms proposer graph capture has only about `0.25 ms/cycle` host-only headroom and that the next code margin is still verifier reduced-DAG batching. |
| E2E speculative vs AR (post-#107) | `hip_gfx1100` | W7900. MTP: smoke B=3 batched graph-auto quicksort D32. DFlash 35B: bench 4 prompts D32 gate 0.65 graph-auto. DFlash 27B: bench 4 prompts D64 gate 0.90 branch_copy graph-auto. | All exact. **35B-A3B MTP 0.67x** (72.6 vs 111.2 tok/s, C_B 3.57); **35B DFlash 0.30x** (drafter-bound); **27B-dense DFlash 1.164x** (38.9 vs 32.7 tok/s, per-prompt 0.94-1.42). 27B has no MTP head. | [`2026-06-11-hipengine-e2e-mtp-dflash-vs-ar-27b-35b.json`](results/2026-06-11-hipengine-e2e-mtp-dflash-vs-ar-27b-35b.json) | 2026-06-11 | Speculative beats AR only where AR is expensive (27B dense). 35B MTP break-even needs cycle 32.2->21.5 ms: proposer drafting + verify busy. |
| MTP B=3 locked baseline/profile refresh | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, quicksort 90-token prompt, D32, `scripts/mtp_chain_e2e_smoke.py --proposal-impl persistent_device --chain-attn-mode batched --graph-mode auto` plus `scripts/mtp_verifier_rocprof.py --graph-mode auto --steady-state-skip 2`. | Exact same-session AR. Fresh baseline `84.314` vs `111.769 tok/s` = `0.754x` (best locked row remains `0.758x`); accepted lengths unchanged. Profile slice: `11` verifier passes, `19.73 ms/pass` host, `15.33 ms/pass` kernel, `972` calls/pass; top families are native prefill attention, MoE gate/up dual GEMV, GDN decode, MoE down, and lm-head. | [`baseline`](results/2026-06-11-hipengine-mtp-b3-locked-baseline.json), [`rocprof`](results/2026-06-11-hipengine-mtp-b3-locked-rocprof.json) | 2026-06-11 | P0 audit for the MTP break-even sprint. The first graph/capture cycle makes all-cycle `decode_seconds/cycle` `29.19 ms`; steady cycle markers after warmup are about `23.3 ms`. |
| MTP chunked linear-state commit default | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, locked quicksort D32 B=3 graph-auto verifier profile plus 9-prompt D32 exact suite; `HIPENGINE_LINEAR_STATE_COMMIT_CHUNKED=0` is the old one-CTA-per-row control. | Exact quicksort and exact `9/9` prompt suite with identical accepted lengths and active budgets. Rocprof commit kernel `0.250 -> 0.203 ms/pass`, total verifier kernel `14.395 -> 14.341 ms/pass`, host marker `18.301 -> 18.263 ms/pass`. Prompt-suite verify improved `21.8518 -> 21.8308 ms/cycle`; whole-cycle wall was neutral/noisy `26.9920 -> 27.0228 ms/cycle` while proposal/update moved the other way. | [`off suite`](results/2026-06-11-hipengine-mtp-linear-state-commit-chunked-off-9prompt-d32.json), [`on suite`](results/2026-06-11-hipengine-mtp-linear-state-commit-chunked-on-9prompt-d32.json), [`off rocprof`](results/2026-06-11-hipengine-mtp-linear-state-commit-chunked-off-rocprof.json), [`on rocprof`](results/2026-06-11-hipengine-mtp-linear-state-commit-chunked-on-rocprof.json) | 2026-06-11 | Retained default-on verifier sub-window win. One 27B dense DFlash D16 shared-path smoke also passed. Treat as a micro verifier/commit slice, not a headline throughput row. |
| MTP C-dispatch shared-down output-tiled default | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, locked quicksort D32 B=3 graph-auto verifier profile, no experiment env. C dispatcher uses existing `HIPENGINE_W4_OUTPUT_TILED_PREFILL` for linear-attn shared-down rows in `{2,4,8}`, with multi-row decode fallback. | Exact same-session AR with accepted lengths unchanged. The remaining 30/pass linear shared-down `awq_fusedw4_prefill_fp16` bucket disappears: `w4_single_prefill_smallbatch` `0.350 -> 0 ms/pass`, total verifier kernel `14.594 -> 14.538 ms/pass`, host marker window `18.621 -> 18.538 ms/pass`, calls unchanged at `935/pass`. | [`summary`](results/2026-06-11-hipengine-mtp-cdispatch-shared-down-output-tiled.json), [`rocprof`](results/2026-06-11-hipengine-mtp-cdispatch-shared-down-output-tiled-rocprof.json) | 2026-06-11 | Retained micro-win. This fixes a C-dispatch-only stale path; the Python fallback already had row-aware shared-down routing. |
| MTP GDN VTILE=8 no-hold | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, locked quicksort D32 B=3 graph-auto verifier profile, transient opt-in `HIPENGINE_GDN_CHAIN_VTILE=8`; microbench T4/T8 against numpy f32 oracle. | Exact same-session AR with unchanged accepted lengths. Microbench: VTILE=4 T4/T8 `67.86/118.08 us`, VTILE=8 `67.41/119.31 us`; oracle unchanged (`out_max_abs=1.07e-6`, `leaf=5.96e-8`). Locked profile regressed GDN `1.7559 -> 1.7597 ms/pass` and total verifier kernel `14.5941 -> 14.6308 ms/pass`; VGPR rose `64 -> 80`. | [`summary`](results/2026-06-11-hipengine-mtp-gdn-vtile8-nohold.json), [`rocprof`](results/2026-06-11-hipengine-mtp-gdn-vtile8-rocprof.json) | 2026-06-11 | No code or runtime flag retained. Keep current GDN `VTILE=4`; reopen only for a different design that lowers both GDN and total verifier wall. |
| MTP M16.4 dual split-output output-tiled diagnostic | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, quicksort D32 B=3 locked sprint config plus opt-in `HIPENGINE_W4_DUAL_OUTPUT_TILED_SPLIT_PREFILL=1`; C dispatcher routes linear-attn shared gate/up split outputs to `gemv_awq_dual_pack8_output_tiled_split_transposed_fp16`. | Exact same-session AR; accepted lengths unchanged. Smoke `87.537` vs `112.109 tok/s` = `0.781x` diagnostic. Rocprof slice: `w4_dual_prefill_smallbatch` `30 calls/0.917 ms/pass -> 0`, replaced by 30 output-tiled dual calls at `0.438 ms/pass`; total kernel `15.33 -> 14.87 ms/pass`, host `19.73 -> 19.16 ms/pass`, calls unchanged at `972/pass`. | [`smoke`](results/2026-06-11-hipengine-mtp-m16.4-dual-split-output-tiled-cdispatch-smoke.json), [`rocprof`](results/2026-06-11-hipengine-mtp-m16.4-dual-split-output-tiled-cdispatch-rocprof.json) | 2026-06-11 | Diagnostic/default-off until the 9-prompt exact suite passes. Useful banked headroom but not enough for break-even; next higher-yield levers remain glue launch removal and multi-stream overlap. |
| MTP selected-MoE down staged default-off refresh | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, 9-prompt D32 B=3 prompt suite, persistent proposer, `chain_attn_mode=batched`, verifier graph `auto`, `HIPENGINE_SELECTED_MOE_DOWN_STAGED=0` A/B against the prior default stack. | Exact `9/9` with accepted lengths and visible tokens identical to the prior default. Every prompt improved cycle wall. Aggregate actual ratio `0.6699x -> 0.6784x`, cycle wall `27.648 -> 27.408 ms/cycle` (-0.240), verify `22.377 -> 22.131 ms/cycle` (-0.246), proposal/update `2.045 -> 2.035 ms/cycle` (-0.010). | [`2026-06-11-hipengine-mtp-selected-down-staged-off-9prompt-d32.json`](results/2026-06-11-hipengine-mtp-selected-down-staged-off-9prompt-d32.json) | 2026-06-11 | Promoted by flipping `HIPENGINE_SELECTED_MOE_DOWN_STAGED` to opt-in (`=1`). The staged path was an earlier verifier-window win, but current graph-auto capture-safe barrier/fill overhead makes the unfused fallback faster. |
| MTP MoE C-dispatch selected/shared overlap spike | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, locked quicksort D32 B=3, persistent proposer, `chain_attn_mode=batched`, graph-auto and graph-off A/B. Experimental `HIPENGINE_MOE_C1_C_DISPATCH_OVERLAP=1` split selected/shared branches across main/aux streams inside the real C dispatcher. | **No-hold.** Naive overlap also touched linear-attn prompt prefill and changed the AR continuation; verifier-only gating restored exact locked AR/acceptance. Graph-auto target metric worsened: cycle `26.10 -> 28.29 ms/cycle`, verify `0.266 -> 0.295 s`, MTP `88.70 -> 82.25 tok/s`; steady markers improved `22.60 -> 21.30 ms` but first-cycle/capture cost rose `68.1 -> 112.1 ms`. Graph-off also worsened `37.77 -> 44.22 ms/cycle`. | [`2026-06-11-hipengine-mtp-moe-cdispatch-overlap-nohold.json`](results/2026-06-11-hipengine-mtp-moe-cdispatch-overlap-nohold.json) | 2026-06-11 | Experimental code was removed, not retained. Revisit only with a graph-capture/amortization design that improves all-cycle D32 economics, not just steady markers. |
| MTP #107 verify graph replay exact (keyed-barrier capture fix) | `hip_gfx1100` | W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, quicksort 90-tok, decode 32, `scripts/mtp_chain_e2e_smoke.py --proposal-impl persistent_device --chain-attn-mode batched --graph-mode auto` B=1/B=3 | **exact_ar_match=true at B=1 and B=3 with graph replay on** (was false / rejected in #101). Root cause was not graph dispatch: (1) keyed staged-rotate barrier epochs (`SELECTED_MOE_DOWN_STAGED`, then default-on) are host-side by-value monotonic and frozen at capture (silent race -> 1.4-3.7 logit drift -> argmax flips; later direct passes spun forever on stale epochs); fixed by capture-safe memset-per-launch barriers when verify graphs are active. (2) `_canonicalize_decode_scratch` freed rows=B+1 scratch each cycle; fixed by capture-time scratch snapshot + keepalive. B=1 verify 40.88 -> 17.4 ms/cycle; B=3 33.3 -> 22.1 (-34%), cycle 43.3 -> 32.2, C_B 4.83 -> 3.57, MTP/AR 0.49 -> 0.67x, 55.95 -> 73.24 tok/s. | [`2026-06-10-hipengine-mtp-graph-replay-keyed-barrier-fix.json`](results/2026-06-10-hipengine-mtp-graph-replay-keyed-barrier-fix.json) | 2026-06-10 | Biggest single C_B move so far; not break-even (needs <=2.38). Remaining gap = ~10 ms/cycle proposer+draft host time + verify busy; next: graph the proposer drafts, p_min=0.5 (#100), gated tree (#99). |
| MTP M16.6 verifier GDN chain dv-tiling (T1) | `hip_gfx1100` | W7900/gfx1100 (wavefront=32), Qwen3.6-35B-A3B-PARO packed MTP-BF16, B=3, `scripts/mtp_verifier_rocprof.py --backend hip_gfx1100 --chain-attn-mode batched --decode-tokens 8 --candidate-budget 3` (gate off; CSV post-processed, helper exits 1 on `exact_ar_mismatch` as expected under T1); `scripts/gdn_chain_microbench.py` HIP-graph GPU timing + numpy f32 oracle. | **T1 (KL-gated), adopted 2026-06-09.** Microbench vs cpu_reference `out_max_abs=1.07e-6`, `leaf_max_abs=5.96e-8` (**KL << 0.05**); 555 GDN/linear_attn tests pass. dv-tiling (VTILE=4): each chain block owns 4 consecutive dv columns, grid **4096 -> 1024 blocks**; per-(v_head,t) q/k load + q/k-scale reductions + beta/decay transcendentals computed once/tile; 4 dv state writes coalesce. Rocprof `qwen35_gdn_chain_recurrent` **72.0 -> 53.39 µs/call (-25.8%)** (-32% vs original 78.5), `2.16 -> 1.602 ms/pass` (-0.56 ms/pass); grid 1024 / VGPR 64 / Scratch 0 confirmed. Microbench T4 `86.99 -> 67.76 µs` (-22%), T8 `155.02 -> 118.42 µs` (-24%). `exact_ar_match` flips true->false (~1 ULP FP-reorder at degenerate-prompt boundary) -- accepted under T1, not a KL regression. Tree DFlash kernel untouched. | [`2026-06-09-hipengine-m16-gdn-chain-dvtiling.json`](results/2026-06-09-hipengine-m16-gdn-chain-dvtiling.json) | 2026-06-09 | First win landed under **T1** (verify-path KL gate replaces bit-exact `exact_ar_match`; see `docs/reference/MEGAKERNEL.md` §5/§8.1, `docs/TESTING.md` §4). Combined dispatch + redundancy + coalescing lever. **T1 closed (real-prompt A/B, quicksort B=3, 3 runs):** acceptance byte-identical (0.4615) and `exact_ar_match=true` on the real prompt (flip is degenerate-1-token-only); **C_B unchanged within noise (4.81±0.14 -> 4.80±0.28)** — the -0.56 ms/pass saving is below the dispatch-floored cycle's noise (§9.2). Banked kernel-time headroom; first relaxed profile in `docs/archive/RELAXED.md` §0.1. `2026-06-09-hipengine-m16-gdn-dvtiling-economics-cb.json`. |
| MTP M16.5 verifier GDN chain shuffle reductions | `hip_gfx1100` | W7900/gfx1100 (wavefront=32), Qwen3.6-35B-A3B-PARO packed MTP-BF16, B=3, `scripts/mtp_verifier_rocprof.py --decode-tokens 8 --candidate-budget 3` (6 passes, gate off); `scripts/gdn_chain_microbench.py` HIP-graph GPU timing + numpy f32 oracle. | Exact AR (`exact_ar_match=true` at decode-tokens=8); microbench vs numpy delta-rule oracle `out_max_abs=9.5e-7`, `state_max_abs=6.0e-8`; 30 GDN/linear_attn tests pass. Replaces the chain GDN recurrence's 4 per-token LDS+`__syncthreads` tree-reductions with single-wavefront warp-shuffle reductions (32-thread block when `head_k_dim<=128`; zero reduction LDS/syncs). Rocprof `qwen35_gdn_chain_recurrent` `78.5 -> 72.0 µs/call` (-8.3%), GDN `14.137 -> 12.959 ms / 180 calls` (`2.36 -> 2.16 ms/pass`), total kernel `13.84 -> 13.61 ms/pass`. Tree DFlash kernel untouched. | [`2026-06-09-hipengine-mtp-m16.5-gdn-chain-shuffle-reductions.json`](results/2026-06-09-hipengine-mtp-m16.5-gdn-chain-shuffle-reductions.json) | 2026-06-09 | GDN is the biggest verify-cycle family; the GPU is already saturated (4096 blocks) so the win is per-block sync removal. Exact-safe (f32-accumulated recurrence, reassociation only). Next lever: per-(v_head,t) scalars (q/k scales, beta, decay transcendentals) are recomputed by all 128 dv blocks per head -- a pre-pass could remove that redundancy. |
| MTP M16.4 verifier single-W4 output-tiled prefill | `hip_gfx1100` | `HIPENGINE_W4_OUTPUT_TILED_PREFILL` default-on (opt-out `=0`). W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP-BF16, B=3, `scripts/mtp_verifier_rocprof.py --decode-tokens 8 --candidate-budget 3` (5 passes); decode-tokens=4 cross-check (1 pass). | Exact AR (byte-exact gate 192/192; `exact_ar_match=true` at decode-tokens=8 default-on). Routes single-output W4 projections (`o_proj`/`v_proj`/`out_proj`, rows in {2,4,8}) from the WMMA `awq_fusedw4_prefill_*` small-batch kernel to the byte-exact output-column-tiled GEMV (`gemv_awq_pack8_output_tiled_(transposed_)fp16`, bit-identical to AR's per-row rows==1 GEMV). Rocprof B=3 decode-tokens=8: `w4_single_prefill_smallbatch` `60/2.553 -> 36/0.792 ms/pass`, net single-W4 `-1.17 ms/pass`, total kernel `17.02 -> 16.07 ms/pass` (-5.6%); decode-tokens=4: `13.60 -> 12.15` (-10.7%); launches/pass unchanged. | [`2026-06-09-hipengine-mtp-m16.4-w4-output-tiled-prefill.json`](results/2026-06-09-hipengine-mtp-m16.4-w4-output-tiled-prefill.json) | 2026-06-09 | First measured M16 gain (M16.1/M16.2 were diagnostics). Exact-safe (bit-identical kernel, no prompt can change output). Only the `project_pack8` rows-in-{2,4,8} single sites convert; the remaining single-prefill and the `w4_dual_prefill_smallbatch` duals (byte-exact dual output-tiled kernel exists) are the next M16.4 step. |
| MTP M15.1 verifier projection weight-amortization | `hip_gfx1100` | Exact commands embedded in the artifact. W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP target, stable quicksort prompt, D32, `--chain-attn-mode decode_batched --graph-mode off`, B=3/B=5, 3 runs; rocprof B=3, `--steady-state-skip 2`. `HIPENGINE_W4_MULTI_ROW_SMALL_BATCH` default-on (opt-out `=0`). | Exact same-session AR on every run. Switches the small-batch (`2<=tokens<=7`) linear QKV/Z (30 layers) and full Q/K (10 layers) projections from per-row single GEMVs to the bit-exact weight-amortized `gemv_awq_pack8_multi_row_decode_transposed_fp16` (weight tile read once for all B+1 rows). Rocprof B=3: `w4_single_gemv` family `2.460 -> 1.873 ms/pass` (-23.9%), total kernel `17.05 -> 16.33 ms/pass` (-4.2%), launches/pass unchanged (981). Economics `verify_ms/cycle` min `35.55 -> 34.71` (-2.4%) at B=3 and `42.45 -> 40.82` (-3.8%) at B=5; bit-exact for rows {2,3,4,5,6,8}. | [`2026-06-08-hipengine-mtp-m15.1-verifier-projection-multirow.json`](results/2026-06-08-hipengine-mtp-m15.1-verifier-projection-multirow.json) | 2026-06-08 | Default-on exact-safe speed step (kernel is bit-identical to the per-row GEMV, so no prompt can change output). Modest overall because projection GEMVs are ~14% of verifier kernel time; the win scales with B. Historical larger prefill-style W4 sites are now covered on the exact path: `shared_gate_up` by M16.4 split-output output-tiled routing and `single_linear_out`/`single_full_v` by 2026-06-11 M12.6 exact gates. |
| M16.1 HIP graph-replay per-node cost (dispatch floor) | `hip_gfx1100` | `HIPENGINE_HIP_ARCH=gfx1100 HIP_VISIBLE_DEVICES=0 python3 scripts/graph_node_microbench.py --counts 50,100,200,500,941,2000 --reps 80 --warmup 20 --require-cached-build --compiler-version-file /tmp/hipengine-hipcc-version.txt`. Trivial one-block kernel issued back-to-back N times from a single C call (zero Python per-node); same C burst captured into one HIP graph + replayed steady-state. W7900/gfx1100, 3 runs. | **Clean per-node dispatch floor is ~`5.6 µs/node`** (converged 50→2000), and a HIP graph is **`1.00×`** vs a native launch loop at N=941 (`direct 5.61` vs `graph 5.61 µs/node`). graphs do **not** beat a native loop because the floor is GPU-side dispatch. **(The follow-up M16.2 row CORRECTS the residual read below: the gap above the 1-block floor is grid-size dispatch, not host overhead.)** | [`2026-06-08-hipengine-m16.1-graph-node-replay-microbench.json`](results/2026-06-08-hipengine-m16.1-graph-node-replay-microbench.json) | 2026-06-08 | Diagnostic (noop kernel; no correctness gate applies). Floor + graph-neutral confirmed; the *strategy* read ("native loop is the lever") was superseded by M16.2 — see that row. Re-confirms M12.1/M13.D "graph neutral" in clean isolation. |
| M16.2 launch-cost arg+grid scaling (native loop predicted parity) | `hip_gfx1100` | `python3 scripts/graph_node_microbench.py --kernels tiny,wide --counts 200,941,2000 --grid-sweep 1,128,1024,2048,8192,65536 --grid-sweep-count 941 --reps 80 --warmup 20 --require-cached-build --compiler-version-file /tmp/hipengine-hipcc-version.txt`. Adds a 16-arg kernel + a forced grid-size sweep to the M16.1 harness. W7900/gfx1100. | **Per-launch cost is arg-count-independent** (2-arg `5.62` = 16-arg `5.62` µs/launch at N=941) but **scales with grid size**: `1024 blk → 7.27`, `2048 → 7.97`, `8192 → 12.19`, `65536 → 51.40` µs/launch; graph replay is only `1.02–1.13×` even at large grids. Real hot W4 GEMVs launch `dim3(out_packed, rows)` = thousands of blocks, so the ~`12–20 µs/op` residual is **GPU command-processor workgroup scheduling**, not host/Python (M14.dispatch.1 removed Python → parity) and not arg-marshaling. | [`2026-06-08-hipengine-m16.2-launch-cost-arg-grid-scaling.json`](results/2026-06-08-hipengine-m16.2-launch-cost-arg-grid-scaling.json) | 2026-06-08 | Diagnostic (noop kernels). **Disproves M16.2's premise:** a native verify loop issues the same `hipLaunchKernelGGL` with the same grids → predicted **parity**; graphs (M16.5) neutral. The sole launch-residual lever is **M16.3 (fewer/larger kernels)** — fewer dispatch payments + more compute-per-launch to hide dispatch — then **M16.4** for kernel time. |
| MTP small-B decode full-attention verifier | `hip_gfx1100` | Exact commands are embedded in the artifact. W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP target, stable quicksort prompt, D32, `--chain-attn-mode decode_batched --graph-mode off`; rocprof uses B=3 and `rocprofv3 --kernel-trace --marker-trace`. | Exact same-session AR for B=3/B=5 and finite validated top-1 values in D8 smoke. MTP cycle cost improves vs prefill-batched baseline: B=3 `5.46 -> 4.39` (-19.6%), B=5 `6.83 -> 6.23` (-8.7%). Rocprof B=3 replaces native prefill attention `1.88 ms/pass` with decode context+reduce `0.42 ms/pass`; full-attn attention+KV is `1.91 -> 0.45 ms/pass` (-76.7%). | [`2026-06-07-hipengine-mtp-small-b-decode-full-attn.json`](results/2026-06-07-hipengine-mtp-small-b-decode-full-attn.json) | 2026-06-07 | Diagnostic/default-available mode, not a promoted throughput row: MTP remains below AR and `decode_batched` is graph-off-only until split-count graph buckets are implemented. Fallbacks remain `chain_attn_mode=c1_loop` and `batched`. |
| MTP shared-verifier rocprof family rollup | `hip_gfx1100` | Exact commands are embedded in the artifact. W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP target, stable quicksort prompt, B=3/D32, `scripts/mtp_verifier_rocprof.py --chain-attn-mode batched --steady-state-skip 2` under `rocprofv3 --kernel-trace --marker-trace`. | Exact same-session AR. Steady-state verify window is `37.88 ms/pass`: summed kernels `18.46 ms/pass`, host/D2H/launch/sync residual `19.42 ms/pass` (51.3%). Biggest GPU buckets: shared+dense W4 projection `6.58 ms/pass` and 300 calls/pass, selected MoE `4.98 ms/pass` and 400 calls/pass, linear Conv/GDN `2.73 ms/pass`. LM-head/top1 is `1.45 ms/pass`; commit/copy/accept kernels are only `0.29 ms/pass`. | [`2026-06-07-hipengine-mtp-verifier-rocprof-family-rollup.json`](results/2026-06-07-hipengine-mtp-verifier-rocprof-family-rollup.json) | 2026-06-07 | Diagnostic profile for Task #29. Largest wall target is not a single kernel; it is launch/sync/D2H residual plus high call counts. Kernel names do not distinguish shared-expert vs dense/full projection W4 callsites, so callsite markers are the next profiling refinement. |
| Economics re-run (current tree: merge-fix + M15.x + M16.4) | `hip_gfx1100` | W7900/gfx1100. MTP: `scripts/mtp_verifier_economics.py --decode-tokens 32 --candidate-budgets 3,5 --chain-attn-mode batched` (35B-A3B, quicksort). DFlash: `scripts/dflash_chain_e2e_bench.py --decode-tokens 32 --draft-budgets 4,8` (35B-A3B) and `--max-prompts 9 --decode-tokens 64 --draft-budgets 4 --draft-top-k 2 --whole-cycle-gate 0.90` (27B-dense). | All rows exact same-session AR. **MTP 35B-A3B** B=3 `0.519x` (53.7 vs 103.5 tok/s, C_B `5.46->4.67`), B=5 `0.461x` (C_B `6.83->6.23`). **DFlash 35B-A3B** B=4 `0.400x` (40.4 vs 100.8 tok/s), B=8 `0.297x`. **DFlash 27B-dense + gate 0.90** `1.1615x` (37.78 vs 32.53 tok/s, 9/9 exact; prior `1.147x`). | [`2026-06-09-hipengine-economics-rerun-mtp-dflash-35b-27b.json`](results/2026-06-09-hipengine-economics-rerun-mtp-dflash-35b-27b.json) | 2026-06-09 | Picture unchanged: speculative wins on the dense 27B (expensive AR) but not the A3B MoE (cheap 3B-active AR ~103 tok/s). MTP 35B needs C_B `4.67 -> <=2.385` (~halve) for break-even at current accept — the M16.3 megakernel lever (verify cycle ~35 ms is dispatch-bound, not the ~16 ms kernel time M16.4 trimmed). |
| Shared verifier economics baseline (MTP B=3/5 + DFlash B=4/8) | `hip_gfx1100` | Exact commands are embedded in the artifact. W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP target, z-lab DFlash drafter, stable quicksort prompt, D32, graph off. | Exact same-session AR on all 4 rows. MTP cycle cost `C_B`: B=3 `5.46`, B=5 `6.83`; DFlash: B=4 `5.56`, B=8 `6.65`. Target verify seconds: MTP `0.505/0.511`, DFlash `0.646/0.783`. Rows/output: MTP `1.625/2.000`, DFlash `2.531/4.531`. External peak VRAM: MTP `22.38 GiB`, DFlash `20.41 GiB`. | [`2026-06-07-hipengine-verifier-economics-mtp-dflash-baseline.json`](results/2026-06-07-hipengine-verifier-economics-mtp-dflash-baseline.json) | 2026-06-07 | Diagnostic baseline for Task #28. No priority-order change: budget growth and graph-off rows remain unattractive; keep focus on target verifier row/cycle cost and exact low-cost commit. |
| MTP selected-MoE down staged historical default | `hip_gfx1100` | Exact commands are embedded in the artifact. W7900/gfx1100, Qwen3.6-35B-A3B-PARO packed MTP target, B=3/decode4 verifier rocprof via `scripts/mtp_verifier_rocprof.py --chain-attn-mode batched`; correctness via targeted pytest, tiny FP16 kernel parity, MTP exact smoke, and 35B DFlash chain smoke. | Exact MTP smoke and DFlash one-prompt smoke pass. The then-default path used 64-thread selected GEMV plus staged selected SiLU/down-rotate + ids-tensor down GEMV for verifier `tokens>1`: rocprof verifier kernel calls/pass `1019.00 -> 989.33` (-2.9%) and kernel time/pass `15.369 -> 14.949 ms` (-2.7%) vs prior 128-thread unfused selected-down baseline. | [`2026-06-03-hipengine-mtp-selected-moe-down-staged-default.json`](results/2026-06-03-hipengine-mtp-selected-moe-down-staged-default.json) | 2026-06-03 | Superseded on 2026-06-11: current graph-auto suite is faster with staged-down disabled, so `HIPENGINE_SELECTED_MOE_DOWN_STAGED=1` is now opt-in only. |
| DFlash 27B deployable online confidence gate | `hip_gfx1100` | Exact commands in the artifact. GPU0/W7900, Qwen3.6-27B-PARO dense + z-lab DFlash, `--max-prompts 9 --decode-tokens 64 --draft-budgets 4 --draft-top-k 2 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode branch_copy --adaptive-budget off`; gate via `--whole-cycle-gate <thr>` (CLI flag; env `HIPENGINE_DFLASH_WHOLE_CYCLE_GATE=<thr>` retained as backward-compat override; resolved threshold recorded in artifact `workload.whole_cycle_gate`); oracle via `HIPENGINE_DFLASH_CONF_ORACLE_OUT=<jsonl>`. | Exact `9/9` on every row. The drafter's depth-1 top-1 softmax prob `p1` predicts acceptance (corr `0.705`; `p1` mean `0.669` when accept=0 vs `0.954` when accept≥1). A **whole-cycle** gate (full chain if `p1≥thr` else AR — not the mid-chain `--draft-p-min` which hurts at `0.92x`) lifts all-chain `1.027x` → **`1.147x` AR** at `thr=0.90` (sweep `0.85/0.90/0.95 = 1.099/1.147/1.106`), **online with no prompt history**. | [`2026-06-08-hipengine-dflash-deployable-confidence-gate.json`](results/2026-06-08-hipengine-dflash-deployable-confidence-gate.json) | 2026-06-08 | First deployable >1.10x exact DFlash row: online/per-cycle, no prior history, vs the non-deployable offline profile-route `1.35x`. Threshold is per-model (clean-separation ~0.9 here) calibrated from the oracle. CLI flag `--whole-cycle-gate` landed 2026-06-08 (exact-AR re-verified on a 1–2 prompt smoke; metric unchanged). Remaining follow-ups: engine DFlash decode API; threshold auto-calibration. |
| DFlash 27B zero-probe graph-aware profile route + verifier graph | `hip_gfx1100` | Exact commands are embedded in the artifacts. Rows use GPU0/W7900 via `HIP_VISIBLE_DEVICES=0`, Qwen3.6-27B-PARO dense + z-lab DFlash, `--draft-budgets 4 --decode-tokens 64 --verifier-mode native_bulk_bplus1 --verifier-graph auto --full-attn-chain-mode batched`. The graph-aware manifest was regenerated from an exact all-chain verifier-graph row with `--min-chain-speedup 1.0 --default-route ar`; latest row uses `--canonical-commit-mode bulk_direct --drafter-query-mode budget_prefix --terminal-ar-tokens 5`, opt-in `HIPENGINE_SMALL_BATCH_DECODE_THRESHOLD=4`, and `HIPENGINE_W4_MULTI_ROW_PACK8_SITES=full_qk,linear_qkv_z,dense_gate_up,single_full_o,single_full_v,single_linear_out,single_shared_down,single_dense_down`; the regenerated threshold4 manifest routes exact/profitable function-continuation to chain while keeping json-YAML and sort-third on AR. | Exact `9/9`. Profile-history routing selected 5 chain winners and 4 AR fallbacks before graph, reaching `1.061x` AR (`34.63 tok/s`). Adding verifier graph reached `1.137x` AR (`36.81 tok/s`). Rebuilding the manifest from graph-aware row speeds adds quicksort and short-GSM8K to chain, for 7 chain / 2 AR and `1.161x` AR (`37.55 tok/s`). `bulk_direct` stays exact on this gate and reaches `1.176x` AR (`38.22 tok/s`); budget-prefix drafter query nudges that to `1.183x` AR (`38.65 tok/s`); adding `single_full_v` reaches `1.201x` AR (`38.99 tok/s`); adding `single_linear_out` reaches `1.234x` AR (`40.22 tok/s`); threshold=4 with json-YAML routed to AR reaches `1.253x` AR (`40.69 tok/s`); regenerating the threshold4 route adds function-continuation as a chain winner and reaches `1.265x` AR (`40.94 tok/s`); default-off terminal AR tail routing reaches a 3-run median `1.298x` AR (`42.07 tok/s`); adding manifest-provided per-prompt terminal AR cutoffs lets json-YAML run chain for its safe prefix and AR for `terminal_ar_tokens=20`, reaching a 3-run median `1.350x` AR (`43.76 tok/s`). | [`profile route`](results/2026-05-31-hipengine-dflash-27b-profile-route-multiloop.json), [`profile route + verifier graph`](results/2026-05-31-hipengine-dflash-27b-profile-route-verifier-graph.json), [`graph-aware route + verifier graph`](results/2026-05-31-hipengine-dflash-27b-graph-aware-profile-route.json), [`graph-aware route + graph + bulk_direct`](results/2026-05-31-hipengine-dflash-27b-graph-aware-route-bulk-direct.json), [`graph-aware route + budget_prefix`](results/2026-05-31-hipengine-dflash-27b-graph-aware-route-budget-prefix.json), [`graph-aware route + single_full_v`](results/2026-05-31-hipengine-dflash-27b-graph-aware-route-single-full-v.json), [`graph-aware route + single_linear_out`](results/2026-05-31-hipengine-dflash-27b-graph-aware-route-single-linear-out.json), [`threshold4 json→AR route`](results/2026-05-31-hipengine-dflash-27b-threshold4-json-ar-route.json), [`threshold4 regenerated route`](results/2026-05-31-hipengine-dflash-27b-threshold4-regenerated-route.json), [`threshold4 terminal AR tail`](results/2026-05-31-hipengine-dflash-27b-threshold4-terminal-ar-tail.json), [`threshold4 json terminal20 route`](results/2026-05-31-hipengine-dflash-27b-threshold4-json-terminal20-route.json) | 2026-05-31 | Diagnostic/non-promoted despite clearing the numeric `>1.10x` gate: it depends on prior prompt history rather than a deployable classifier, verifier graph auto remains opt-in, `bulk_direct` exactness is only established for this gate, budget-prefix proposals can differ from the z-lab block-query contract, threshold=4 has known non-exact chain rows, and prompt-specific terminal-tail AR routing is only proven on this D64 suite. `single_full_v` and `single_linear_out` were later promoted default-safe by the 2026-06-11 MTP D32 exact gates. |
| DFlash 27B multi-row-decode down-projection default | `hip_gfx1100` | Exact commands are embedded in the artifact. Rows use GPU0/W7900 via `HIP_VISIBLE_DEVICES=0`, Qwen3.6-27B-PARO dense + z-lab DFlash, `--draft-budgets 4 --decode-tokens 64 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode branch_copy`. | Exact `9/9`. The new no-env default `HIPENGINE_W4_DOWN_PROJ_SMALL_BATCH=multi_row_decode` keeps row-wise GEMV dequantization but shares W4 down-projection weights across verifier rows. Prior row-wise default `0.923x` AR (`30.20 tok/s`) -> new default `0.977x` AR (`31.74 tok/s`), +5.1% spec tok/s; summed target verify `15.75 -> 14.83 s` (-5.8%) with unchanged acceptance (`avg_accept=2.56`, rows/output `1.40`). | [`2026-05-26-hipengine-dflash-27b-multi-row-decode-default.json`](results/2026-05-26-hipengine-dflash-27b-multi-row-decode-default.json) | 2026-05-26 | Diagnostic/default-on exact speed work, not a promoted throughput claim because it remains below AR and the `>1.10x` speed gate. Force prior row-wise path with `HIPENGINE_W4_DOWN_PROJ_SMALL_BATCH=gemv`; `multi_row` remains the rejected prefill-dequant diagnostic. |
| DFlash GPU1 exact-dequant multi-row/profile route | `hip_gfx1100` | Exact commands are embedded in the artifact. Rows use GPU1 via `HIP_VISIBLE_DEVICES=1` (RX 7900 XTX), 35B A3B packed target + z-lab DFlash, `--draft-budgets 4 --decode-tokens 16 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode branch_copy`; `HIPENGINE_W4_DOWN_PROJ_SMALL_BATCH=multi_row_decode` is opt-in. | Synthetic GPU test: `multi_row_decode` is bit-exact vs row-wise pack8 GEMV for rows `{2,5,8}`. Full-model 35B A3B B=4/D16 4-prompt slice stays exact `4/4`; opt-in multi-row decode moves all-chain DFlash `44.97 -> 46.87 tok/s` (+4.2%) and summed target verify seconds `1.200 -> 1.144` (-4.6%) but remains below AR. Generated zero-probe profile route selects AR for all four prompts and measures exact `1.021x` AR (plain-AR variance, no speculative win). | [`2026-05-26-hipengine-dflash-gpu1-multi-row-decode-profile-route.json`](results/2026-05-26-hipengine-dflash-gpu1-multi-row-decode-profile-route.json) | 2026-05-26 | Diagnostic/non-promoted. 27B dense target+drafter OOMs on GPU1; route-manifest builder is retained as the zero-probe/profile-history path; this GPU1 slice has no chain-winning prompts. |
| DFlash 27B adaptive probe guard | `hip_gfx1100` | Exact commands are embedded in the artifact. Rows use Qwen3.6-27B-PARO dense + z-lab DFlash, `scripts/dflash_chain_e2e_bench.py --adaptive-budget on --draft-budgets 4 --decode-tokens 64 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode branch_copy`; default `--adaptive-probe-amortization-tokens` is now `128`. | Exact `9/9`. D64 adaptive with the old 64-token probe guard was `0.976x` AR (`32.03 tok/s`) because every prompt paid a startup probe; the new 128-token guard blocks unamortizable probes at D64 and reaches `0.998x` AR (`32.76 tok/s`), rows/output `1.00`, accepted draft tokens `0`. | [`2026-05-25-hipengine-dflash-27b-adaptive-probe128-guard.json`](results/2026-05-25-hipengine-dflash-27b-adaptive-probe128-guard.json) | 2026-05-25 | Diagnostic/default safety guard. This prevents short-horizon adaptive mode from being worse than AR; it is not a speculative speedup. The all-chain `{AR,chain}` oracle on the same rows is only `1.046x`, so online prompt classification remains the actual routing lever. |
| DFlash 27B B=4 down-projection GEMV default | `hip_gfx1100` | Exact commands are embedded in the artifact. Rows use Qwen3.6-27B-PARO dense + z-lab DFlash, `scripts/dflash_chain_e2e_bench.py --draft-budgets 4 --decode-tokens 64 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode branch_copy`; the retained row is default env after promoting verifier-sized W4 MLP down projections to row-wise pack8 GEMV for `B+1<=8`. | Exact `9/9`. Current B=4 D64 branch-copy 9-prompt suite improves from `0.867x` AR (`28.47 tok/s`) to `0.926x` AR (`30.40 tok/s`), +6.8% relative, with unchanged acceptance (`avg_accept=2.56`, rows/output `1.40`). Selected-region verifier profile moves kernel time `1413.8 -> 1285.1 ms`; `awq_fusedw4_prefill_fp16` drops `555.7 -> 149.3 ms`, while row-wise `gemv_awq_pack8` rises `215.6 -> 469.1 ms`. | [`2026-05-25-hipengine-dflash-27b-down-gemv-default.json`](results/2026-05-25-hipengine-dflash-27b-down-gemv-default.json) | 2026-05-25 | Diagnostic/default-on speed work, not a promoted throughput claim because it remains below AR and the `>1.10x` speed gate. Roll back with `HIPENGINE_W4_DOWN_PROJ_SMALL_BATCH=prefill`; the faster `multi_row` mode stays diagnostic because it failed 9-prompt exactness. |
| DFlash 27B B=4 verifier rocprof/down-projection diagnostic | `hip_gfx1100` | Exact commands are embedded in the artifact. Rows use Qwen3.6-27B-PARO dense + z-lab DFlash, `scripts/dflash_chain_e2e_bench.py --draft-budgets 4 --decode-tokens 64 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched`; selected-region profiler rows use `--rocprof-selected-region dflash_verify` under `rocprofv3 --kernel-trace --selected-regions`. | Verifier-only rocprof shows W4 target projection dominates B=4 verify: `awq_fusedw4_prefill_fp16` is `555.7 ms` (`39.3%`) of selected-region kernel time, with full attention only `62.0 ms` (`4.4%`). Routing shared+dense down projections through existing multi-row W4 cuts one-prompt verify wall `2.00 -> 1.62 s` and speed `0.817x -> 0.971x`, but 9-prompt exactness fails (`8/9`, `code:json_yaml_continuation` token 48). Shared-down-only is exact but not a suite win (`0.863x` vs `0.867x` baseline); canonical replay fixes dense-down exactness but falls to `0.498x` on the 4-prompt slice. | [`2026-05-25-hipengine-dflash-27b-verifier-rocprof-down-proj-diagnostic.json`](results/2026-05-25-hipengine-dflash-27b-verifier-rocprof-down-proj-diagnostic.json) | 2026-05-25 | Diagnostic/non-promoted. Dense-down multi-row is a real verifier-cost lever, but branch-copy canonical state is not exact with it. Next work is lower-cost exact canonicalization or a deterministic dense-down verifier path. |
| DFlash 27B B=4 profile-routing diagnostic | `hip_gfx1100` | Exact commands are embedded in the artifact. Rows use Qwen3.6-27B-PARO dense + z-lab DFlash, `scripts/dflash_chain_e2e_bench.py --draft-budgets 4 --decode-tokens 64 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode branch_copy`; policy rows compare all-chain, balanced `branching_topk K=2`, online one-cycle adaptive probing, and a no-probe profile manifest. | All rows exact. All-chain branch-copy reaches `0.867x` AR and has three prompt winners (`1.028/1.109/1.048x`). Balanced tree is worse on every prompt, aggregate `0.643x`. Existing adaptive probing improves safety but remains below AR (`0.960x`) because one failed probe is expensive and noisy. A no-probe `{AR, chain}` profile route selects the three measured chain winners and reaches `1.015x` AR; offline `{AR,chain,tree}` oracle is `1.019x` and selects tree `0/9`. | [`2026-05-25-hipengine-dflash-27b-routing-profile-diagnostic.json`](results/2026-05-25-hipengine-dflash-27b-routing-profile-diagnostic.json) | 2026-05-25 | Diagnostic/non-promoted. Routing can barely beat AR when the route is known in advance, but it is below the `>1.10x` speed gate and not a deployable online classifier. Next wall is B=4 verifier cost; branch-copy commit/state copies are ~`0.12 ms/cycle`. |
| DFlash B+1=16 verifier prefill threshold | `hip_gfx1100` | Exact commands are embedded in the artifact. Rows use Qwen3.6-27B-PARO dense + z-lab DFlash, `scripts/dflash_chain_e2e_bench.py --draft-budgets 15 --decode-tokens 64 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode bulk_direct`, comparing default, `HIPENGINE_SMALL_BATCH_DECODE_THRESHOLD=16`, and `HIPENGINE_VERIFY_DENSE_GEMV_WMMA=on`. | All rows exact. Default B=15 already exercises the 16-row prefill-style W4 path and reaches `0.582x` AR, with avg accept `2.94`, rows/output `4.02`, and verifier `167.63 ms/cycle`. Forcing the affected sites back to the GEMV cutoff is slower (`0.519x`, verifier `194.19 ms/cycle`). Enabling the skinny A/B WMMA gate at 16 rows is neutral/slower (`0.580x`, verifier `169.51 ms/cycle`). | [`2026-05-25-hipengine-dflash-b15-verifier-prefill-threshold-diagnostic.json`](results/2026-05-25-hipengine-dflash-b15-verifier-prefill-threshold-diagnostic.json) | 2026-05-25 | Diagnostic/non-promoted. Prefill-at-16 is better than forced GEMV, but B=15 remains worse than B=4 because acceptance does not grow enough to amortize 16 verifier rows. |
| DFlash canonical commit / tree topology / Q8 KV triage | `hip_gfx1100` | Exact commands are embedded in the artifact. Main rows use `scripts/dflash_chain_e2e_bench.py --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched`; canonical rows compare `--canonical-commit-mode replay` vs `branch_copy`, topology rows use `--tree-mode {chain_as_tree,branching_topk}`. | Lower-cost canonical commit is the only win in this pass. 27B B=4/D64 four-prompt exact speed improves from safe replay `0.451x` AR to branch-copy `0.859x`; 35B A3B B=4/D32 one-prompt exact speed improves `0.255x -> 0.340x` AR. Bounded live-KV copy is correct but neutral at D64 one-block capacity (`0.8591x -> 0.8595x`). Tree topology rejects promotion: 27B one-prompt `chain_as_tree=0.843x`, `branching_topk K=2 B=4=0.659x`, `B=8=0.612x`. Q8 KV is scoped as a future storage+attention kernel-family port, not an incremental toggle. | [`2026-05-25-hipengine-dflash-canonical-tree-q8-triage.json`](results/2026-05-25-hipengine-dflash-canonical-tree-q8-triage.json) | 2026-05-25 | Diagnostic/non-promoted. Branch-copy should replace replay as the conservative exact speed-work baseline where native chain mode is available; still below AR. |
| DFlash verifier dense-GEMV WMMA gate (default-off) | `hip_gfx1100` | Exact commands are embedded in the artifact. Main A/B rows use `scripts/dflash_chain_e2e_bench.py --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --draft-budgets 4` with and without `HIPENGINE_VERIFY_DENSE_GEMV_WMMA=on`; 27B uses direct-bulk B=4/D64 one prompt, 35B A3B uses safe replay B=4/D32 one prompt. | Added RDNA3 `v_wmma_f32_16x16x16_{f16,bf16}` dense GEMV variants for the true dense verifier family (`project_linear_attention_ab_fp16`) behind `HIPENGINE_VERIFY_DENSE_GEMV_WMMA=on`. Correctness passed, but perf rejected promotion: microbench actual A/B shapes show GEMV faster than WMMA (`5x5120x48` `0.0066` vs `0.0322 ms`; `5x2048x32` `0.0062` vs `0.0159 ms`). Full-model 27B direct-bulk fell `0.862x -> 0.835x` AR and verifier mean `99.17 -> 102.47 ms/cycle`; 35B safe replay fell `0.255x -> 0.242x` AR with verifier `58.26 -> 58.50 ms/cycle`. Existing forced W4 prefill/WMMA dispatch was also exact but slower on 27B (`0.852x`). | [`2026-05-25-hipengine-dflash-verifier-dense-wmma-diagnostic.json`](results/2026-05-25-hipengine-dflash-verifier-dense-wmma-diagnostic.json) | 2026-05-25 | Diagnostic/default-off. The drafter R3.4 WMMA win does not transfer to the verifier's skinny dense A/B projections or current W4 verifier projection dispatch; next verifier work should target lower-cost commit/tree topology/Q8 KV rather than another small-row WMMA flip. |
| DFlash Qwen3.6-27B dense PARO/DFLASH lane | `hip_gfx1100` | Exact validation and benchmark commands are embedded in the artifact. Main retained rows use `scripts/dflash_chain_e2e_bench.py --target-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-27B-PARO/snapshots/84f86409151d4f2ec86dc0b6a096d5f6daa7f207 --drafter-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-27B-DFlash/snapshots/0919688658996800f86b895034249700e9481106 --backend hip_gfx1100 --require-cached-build --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched` with `--canonical-commit-mode {replay,bulk_direct}`. | Dense 27B target validation now passes (`dense_paro_w4`, 2850 target tensors; drafter 58 tensors). B=4/D64 four-prompt safe replay is exact `4/4` but only `14.69 tok/s` vs AR `32.60 tok/s` (`0.451x`). B=4/D64 direct-bulk diagnostic is exact `4/4` and reaches `27.43 tok/s` vs AR `32.69 tok/s` (`0.839x`), avg accept `2.53`, rows/output `1.41`; D160 one-prompt direct-bulk also exact at `0.728x`. One-prompt D64 direct budget sweep exact `6/6`; B1/B2/B4/B8/B12/B15 = `0.556/0.686/0.823/0.706/0.644/0.582x`, so B=4 remains best. | [`2026-05-25-hipengine-dflash-qwen36-27b-w7900-diagnostic.json`](results/2026-05-25-hipengine-dflash-qwen36-27b-w7900-diagnostic.json) | 2026-05-25 | Diagnostic/non-promoted. 27B dense PARO/DFLASH is materially better than the 35B A3B DFlash lane, but safe canonical replay is still far below AR; direct-bulk is promising only if canonical-state equivalence can be proven or replaced by lower-cost exact commit. |
| MTP prompt rendering: raw vs Qwen thinking on/off | `hip_gfx1100` | `HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=. python3 scripts/mtp-bench.py --mode hipengine-current --prompt-names code_python,code_cpp --max-tokens 64 --candidate-budgets 3 --runs 1 --prompt-render raw --proposal-impl persistent_device --backend hip_gfx1100 --hip-arch gfx1100 --chain-attn-mode batched --graph-mode off`; thinking-on/off rows are identical except `--prompt-render qwen_chat_thinking_{on,off}`, with one D32 C++ off/on pair for exact apples-to-apples after the D64 off failure. | Raw D64 code prompts were exact `2/2`, aggregate `0.498x` MTP/AR, acceptance `0.504`, accepted/cycle `1.491`. On `code_python` D64, thinking-on was exact but slower (`0.410x`, acceptance `0.359`, accepted/cycle `1.065`) and thinking-off was worse (`0.352x`, acceptance `0.267`, accepted/cycle `0.778`). On `code_cpp` D32, thinking-on beat thinking-off (`0.496x` vs `0.312x`, acceptance `0.543` vs `0.211`). `code_cpp` D64 thinking-off failed exact-AR with a special-token tail, so it is rejected. | [`2026-05-24-hipengine-mtp-thinking-render-w7900-diagnostic.json`](results/2026-05-24-hipengine-mtp-thinking-render-w7900-diagnostic.json) | 2026-05-24 | Diagnostic/non-promoted. For current Qwen3.6 A3B PARO+MTP, explicit thinking-off is not an MTP acceptance win; raw prompt text remains strongest on this pair, and Qwen chat-template thinking-on is safer than thinking-off. |
| DFlash R3.1 budget sweep (`B={1,2,4,8,12,15}`) | `hip_gfx1100` | Safe replay: `HIPENGINE_HIP_ARCH=gfx1100 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-35B-A3B-DFlash/snapshots/42d3b34d588423cdae7ba8f53a8cf7789346a719 --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --max-prompts 4 --decode-tokens 32 --draft-budgets 1,2,4,8,12,15 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --canonical-commit-mode replay --hardware-gpu 'AMD Radeon Pro W7900'`; direct-bulk diagnostic is identical except `--canonical-commit-mode bulk_direct`. | Safe replay exact `24/24`, aggregate `0.291x` AR; per-budget mean speed B1/B2/B4/B8/B12/B15 = `0.292/0.321/0.343/0.307/0.271/0.273x`, so B=4 is best (quicksort alone prefers B=2). Acceptance saturates after B=4 (`avg_accept 1.89 -> 2.11`) while rows/output rises (`2.84 -> 4.09 -> 6.50`). Direct-bulk D32 diagnostic exact `24/24`, aggregate `0.417x` AR, same B=4 optimum (`0.524x` mean), but remains unsafe for promotion because prior D160 direct-bulk failed exactness on class/json. `--drafter-query-mode budget_prefix` at B=4 was exact but neutral (`0.340x`, drafter `8.91 -> 8.56 ms/cycle`). | [`safe-replay`](results/2026-05-24-hipengine-dflash-r3.1-w7900-budget-sweep-safe-replay-d32-4prompt.json), [`bulk-direct`](results/2026-05-24-hipengine-dflash-r3.1-w7900-budget-sweep-bulk-direct-d32-4prompt.json), [`budget-prefix`](results/2026-05-24-hipengine-dflash-r3.1-w7900-drafter-budget-prefix-b4-d32-4prompt.json) | 2026-05-24 | Diagnostic/non-promoted. Current z-lab drafter `block_size=16`, so native chain can sweep up to B=15 today, not B=24. The measured optimum is B=4; larger budgets do not recover enough acceptance to pay verifier row cost. |
| DFlash R3.1 strict adaptive probe guard | `hip_gfx1100` | D160: `HIPENGINE_HIP_ARCH=gfx1100 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-35B-A3B-DFlash/snapshots/42d3b34d588423cdae7ba8f53a8cf7789346a719 --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --max-prompts 4 --decode-tokens 160 --draft-budgets 4 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --adaptive-budget on --adaptive-min-remaining-tokens 128 --hardware-gpu 'AMD Radeon Pro W7900'`; D32 guard uses the same command with `--max-prompts 9 --decode-tokens 32`. | Adaptive mode now starts in `AR_PROBE`, uses one-cycle probes, demotes after one negative-profit cycle, and defaults `--adaptive-probe-amortization-tokens 64`, so startup/retry probes require `remaining >= min_remaining + 64`. With `--adaptive-min-remaining-tokens 128`, D160 4-prompt and D32 9-prompt both route entirely to AR: `draft_calls=0`, `target_verify_rows_per_output_token=1.0`, exact same-session AR. D160 improved from canonical long-probe `0.820x` AR to `0.995x` AR, per-row `0.991–1.004x`; D32 guard measured `0.991x` AR, row min `0.955x`. `performance_claim=false`. | [`d160`](results/2026-05-24-hipengine-dflash-r3.1-w7900-adaptive-strict-probe-b4-d160-4prompt.json), [`d32-guard`](results/2026-05-24-hipengine-dflash-r3.1-w7900-adaptive-strict-probe-b4-d32-9prompt-guard.json), [`prior-long-probe`](results/2026-05-24-hipengine-dflash-r3.1-w7900-adaptive-canonical-b4-d160-4prompt-diagnostic.json) | 2026-05-24 | Safety diagnostic/non-promoted. This solves failed/negative-profit probe cost for these horizons by declining to speculate until enough remaining tokens exist to amortize a failed probe; DFlash speed promotion still requires a profitable long-horizon probe or lower-cost canonical commit. |
| DFlash R3.7 fused LM-head + argmax rows (default-off) | `hip_gfx1100` | Fused-on: `HIPENGINE_DFLASH_VERIFY_FUSED_LM_HEAD=on HIPENGINE_HIP_ARCH=gfx1100 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-35B-A3B-DFlash/snapshots/42d3b34d588423cdae7ba8f53a8cf7789346a719 --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --max-prompts 9 --decode-tokens 32 --draft-budgets 4 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --hardware-gpu 'AMD Radeon Pro W7900'`; control omits the env flag. | Fused W8A16 LM-head + argmax rows removes the verifier-window full-vocab logits materialization and rocprof shows no `w8a16_linear_multi_row_kernel` or `argmax_rows_stage1_i32_kernel` when enabled. Correctness holds: 6-shape parity test is bit-exact and 9-prompt B=4 D=32 remains exact with identical `avg_accept_length=1.527`. Perf rejects promotion on W7900: fused-off `69.26 tok/s` (`0.637x` AR) vs fused-on `67.52 tok/s` (`0.621x` AR), with verifier `27.04 → 28.00 ms/cycle`. `performance_claim=false`. | [`off`](results/2026-05-24-hipengine-dflash-r3.7-w7900-fused-off-b4-d32-9prompt.json), [`on`](results/2026-05-24-hipengine-dflash-r3.7-w7900-fused-on-b4-d32-9prompt.json) | 2026-05-24 | Diagnostic/default-off. The fused stage-1 grid under-occupies gfx1100 (`243 × 5` long-running blocks instead of vocab-wide blocks), so the architectural gate is closed but the default path stays unfused. |
| DFlash R3.1 adaptive short-horizon guard | `hip_gfx1100` | `HIPENGINE_HIP_ARCH=gfx1100 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-35B-A3B-DFlash/snapshots/42d3b34d588423cdae7ba8f53a8cf7789346a719 --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --max-prompts 4 --decode-tokens 16 --draft-budgets 4 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --adaptive-budget on --adaptive-min-remaining-tokens 128 --hardware-gpu 'AMD Radeon Pro W7900'` | Adaptive controller now has a remaining-token horizon guard plus terminal AR bypass. On the 4-prompt B=4 D=16 gate it routes all cycles through AR with `decision_reason=remaining_tokens_guard`, skips unused drafter hidden-tap/context maintenance, preserves exact same-session AR on all rows, and records aggregate guarded decode `108.64 tok/s` vs AR `108.01 tok/s` (`1.006x`, row range `0.988–1.028x`). `draft_calls=0`, `target_verify_rows_per_output_token=1.0`, `performance_claim=false` because this is a controller safety diagnostic, not a speculative speedup. | [`2026-05-24-hipengine-dflash-r3.1-w7900-adaptive-horizon-bypass-b4-d16-4prompt.json`](results/2026-05-24-hipengine-dflash-r3.1-w7900-adaptive-horizon-bypass-b4-d16-4prompt.json) | 2026-05-24 | Confirms short prompts can avoid DFlash probe loss. Long-horizon prompts still need a separate retained guard with speculative cycles enabled before default-on promotion. |
| DFlash R3.1 native-bulk→c=1 adaptive fallback handoff | `hip_gfx1100` | `HIPENGINE_HIP_ARCH=gfx1100 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model ~/.cache/huggingface/hub/models--z-lab--Qwen3.6-35B-A3B-DFlash/snapshots/42d3b34d588423cdae7ba8f53a8cf7789346a719 --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --max-prompts 4 --decode-tokens 16 --draft-budgets 4 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --adaptive-budget on --hardware-gpu 'AMD Radeon Pro W7900'` | Native bulk verifier commits now canonicalize resident c=1 decode scratch (linear-attention split views plus MoE/MLP scratch) before adaptive AR fallback. Acceptance gate: exact same-session AR on all 4 prompts, finite logits, aggregate DFlash `57.96 tok/s` vs AR `109.60 tok/s` (`0.529x`, diagnostic only). AR fallback cycles: 24 total, mean/p50/min/max `9.90/9.60/9.57/13.15 ms`, replacing the interim root-only bulk fallback (`~18 ms/token`) and the pre-fix c=1 divergence. `performance_claim=false`. | [`2026-05-24-hipengine-dflash-r3.1-w7900-c1-fallback-handoff.json`](results/2026-05-24-hipengine-dflash-r3.1-w7900-c1-fallback-handoff.json) | 2026-05-24 | Correctness/perf diagnostic for Task #34. Handoff blocker fixed; adaptive controller remains default-off until the full 9-prompt guard passes and DFlash economics improve. |
| DFlash R3.4 WMMA drafter dense kernels (default-on) | `hip_gfx1100` | `python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model z-lab/Qwen3.6-35B-A3B-DFlash --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --max-prompts 9 --decode-tokens 32 --draft-budgets 4 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --hardware-gpu 'AMD Radeon Pro W7900'`; control runs the same with `HIPENGINE_DFLASH_DRAFTER_DENSE=naive` | RDNA3 native `v_wmma_f32_16x16x16_bf16` BF16-to-{BF16,F32} dense kernels for the DFlash drafter, registered as `KernelKey("hip_gfx1100", "dflash_dense", "w4_paro", "bf16_to_{bf16,f32}_wmma")` and dispatched default-on via `HIPENGINE_DFLASH_DRAFTER_DENSE=wmma` (set `naive` to revert). Microbench: BF16 16x2048x2048 `0.182 → 0.056 ms` (3.2x), 16x2048x6144 `0.523 → 0.091 ms` (5.7x), 16x6144x2048 `0.463 → 0.096 ms` (4.8x), 16x2048x512 `0.081 → 0.047 ms` (1.7x). 9-prompt same-session DFlash: aggregate `0.446 → 0.636x` AR (+42% relative), drafter wall `23.50 → 9.09 ms/cycle` (-61%), cycle wall `52.83 → 37.21 ms/cycle` (-29%); exact-AR holds on all 9 prompts; per-prompt delta `+0.14 → +0.25`, best prompt `0.911x` (class_continuation). `performance_claim=false` (still <1.0x AR). | [`microbench-naive`](results/2026-05-23-hipengine-dflash-r3.3-w7900-dense-microbench.json), [`microbench-wmma`](results/2026-05-23-hipengine-dflash-r3.4-w7900-dense-wmma-microbench.json), [`9p-on`](results/2026-05-23-hipengine-dflash-r3.4-w7900-wmma-on-b4-d32-9prompt.json), [`9p-off`](results/2026-05-23-hipengine-dflash-r3.4-w7900-wmma-off-b4-d32-9prompt-control.json) | 2026-05-23 | Diagnostic/default-on. Largest measured DFlash drafter lever to date; still does not break-even vs AR. R3.4 alone is necessary but insufficient; verifier-side work (R3.6/R3.7) and topology (R3.5) still required. |
| DFlash R3.3 drafter dense roofline (paper + GPU sanity) | `hip_gfx1100` | `python3 scripts/dflash_dense_microbench.py --compiler-version-file /tmp/hipengine-hipcc-version.txt --loops 20 --warmup 5 --hardware-gpu 'AMD Radeon Pro W7900' --json benchmarks/results/2026-05-23-hipengine-dflash-r3.3-w7900-dense-microbench.json` | Documented current naive `dflash_dense_bf16_to_{bf16,f32}` kernels at 3-6% of W7900 BW (`864 GB/s`) across the actual z-lab drafter shape mix. Per-cycle dense work measured at `16.32 ms`, ~83% of the R2.2 synchronized decoder wall (`19.60 ms`). 30% BW WMMA projection: dense `16.3 → ~3.0 ms`, decoder `19.6 → ~6.3 ms`, cycle `62.1 → ~48.8 ms` (later realized in R3.4). | [`microbench`](results/2026-05-23-hipengine-dflash-r3.3-w7900-dense-microbench.json), [doc](../docs/reference/DRAFTER_DENSE_ROOFLINE.md) | 2026-05-23 | Diagnostic/non-promoted. Paper roofline + GPU sanity enabled the R3.4 implementation. |

| DFlash R2.3 cross_bucket graph cache (rejected default-on, opt-in only) | `hip_gfx1100` | `python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model z-lab/Qwen3.6-35B-A3B-DFlash --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --max-prompts 4 --decode-tokens 16 --draft-budgets 4 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --drafter-graph auto --drafter-bucket cross_bucket --hardware-gpu 'AMD Radeon Pro W7900'` | New bucketed GQA attention kernel (compact two-pass over `[0..live)` then `[bucket..bucket+B)`, device-resident `live_context_len` scalar) plus BeeLlama-style `cross_bucket()` graph cache key. Validation `0` failures across 4 buckets / 22 replays; 85% cache-hit replay rate; same-session AR exact-match preserved. Aggregate AR `0.389x` vs R2.2 `0.413x` (-6%); drafter `28.23 ms/cycle` mean vs R2.2 `23.87 ms/cycle` (+18%); verifier unchanged. Per-cycle replay math: replay `~24.2 ms` vs R2.2 direct `~23.75 ms` saves only `~0.45 ms` = `~3.6 us` per kernel launch over `~124` launches/cycle. W7900 DFlash drafter is GPU-kernel-bound (8 decoder layers `~19.6 ms/cycle` synced), not host-launch-bound. `performance_claim=false`. | [`r2.3-w7900`](results/2026-05-23-hipengine-dflash-r2.3-w7900-b4-d16-4prompt-diagnostic.json), [`r2.2-baseline`](results/2026-05-23-hipengine-dflash-r2.2-w7900-b4-d16-4prompt-diagnostic.json) | 2026-05-23 | Diagnostic/non-promoted. R2.3 architecture works end-to-end (correctness gated, bucket key reuses, bit-equivalent direct↔replay) but doesn't move the W7900 wallclock because drafter cycle is GPU-kernel-bound. Kept as `--drafter-bucket cross_bucket` opt-in for future workloads where launch overhead dominates (smaller drafter, more cycles per bucket). |
| DFlash R2.2 z-lab drafter chain E2E | `hip_gfx1100` | `python3 scripts/dflash_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --drafter-model z-lab/Qwen3.6-35B-A3B-DFlash --backend hip_gfx1100 --compiler-version-file /tmp/hipengine-hipcc-version.txt --max-prompts 4 --decode-tokens 16 --draft-budgets 4 --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --hardware-gpu 'AMD Radeon Pro W7900'` | z-lab drafter is now available and validates (`91/91` tensors) with local target (`722/722`). Exact same-session AR equality and finite logits on quicksort + 3 representative code prompts. Aggregate AR `108.17 tok/s`; DFlash `44.69 tok/s` = `0.413x` AR, improving over Round-1 `0.289x` but still not promotable. Acceptance avg `1.42` draft tokens/cycle, visible `2.46` tokens/cycle; wall split: verifier `31.1 ms/cycle`, drafter `23.8 ms/cycle`, total `55.1 ms/cycle`. Sync-phase companion on one prompt shows drafter decoder layers dominate (`19.6 ms/cycle`), while context/KV cache update is already negligible (`0.022 ms/cycle`, rebuild rows `0`). `performance_claim=false`. | [`main`](results/2026-05-23-hipengine-dflash-r2.2-w7900-b4-d16-4prompt-diagnostic.json), [`sync-phase`](results/2026-05-23-hipengine-dflash-r2.2-w7900-b4-d8-sync-phase-diagnostic.json) | 2026-05-23 | Diagnostic/non-promoted. R2.2 is complete for correctness and model availability, but chain DFlash still loses to AR. R2.5-style K/V caching is already active; next levers are shape-safe drafter graphing/decoder kernels plus verifier cost reduction. |
| MTP M14.dispatch.1 prewarm C-side MoE dispatcher | `hip_gfx1100` | Clean GPU-idle 9-prompt suite at B=3, batched, max-tokens=64 via `scripts/mtp-bench.py --mode hipengine-current`; env-off baseline and `HIPENGINE_MOE_C1_C_DISPATCH=1` post-fix. | Exact-AR holds on all 9 prompts. The prior env-on regression was a one-time lazy warmup artifact (`code_python` cycle 1 `271.8 ms` before prewarm vs `64.0 ms` after). Post-fix suite is parity: cycle_cost `off=3.707`, `on=3.696`; verify `24.92→24.81 ms/cycle`. `performance_claim=false`; dispatcher is default-on after this validation, with `HIPENGINE_MOE_C1_C_DISPATCH=0` opt-out. | [`off`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-m14.dispatch.1-prewarm-off-baseline.json), [`on`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-m14.dispatch.1-prewarm-on-diagnostic.json) | 2026-05-23 | Diagnostic/non-promoted. Key lesson: exclude one-time ctypes/build-cache setup from verifier-cycle economics; rocprof skipped first cycles and therefore masked the artifact. |
| MTP M13.D graph replay re-eval after M13.B.0 | `hip_gfx1100` | 9-prompt suite at B=3, batched, max-tokens=64, three runs: `--graph-mode={off,auto,validate}` via `scripts/mtp-bench.py --mode hipengine-current`. | Exact-AR holds on all 3 modes. cycle_cost: `off=3.639`, `auto=3.782` (+3.9% worse), `validate=7.727` (+112%, validate overhead).  M13.D acceptance gate was `≥5% improvement` from graph capture; **failed** — auto is 3.9% worse than off.  Conclusion same as M12.1: ROCm 7.x graph-launch overhead is comparable to direct dispatch at >900 launches/pass. Graph capture infra stays opt-in pending further launch reductions (M14.dispatch.1 + M14.fuse.*). `performance_claim=false`. | [`off`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-m13.d-graphoff.json), [`auto`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-m13.d-graphauto-rejected.json), [`validate`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-m13.d-graphvalidate-rejected.json) | 2026-05-23 | Diagnostic/non-promoted.  Closes the M13 phase: graph replay is parked until dispatch overhead drops enough to make it competitive. |
| MTP M13.B.2 shared-expert fused rotate+dual GEMV (rejected default-on) | `hip_gfx1100` | rocprof via `scripts/mtp_verifier_rocprof.py --backend hip_gfx1100 --chain-attn-mode batched --decode-tokens 32 --candidate-budget 3`, run with `HIPENGINE_SHARED_EXPERT_FUSED_ROTATE=1` vs `=0`. | Exact-AR holds (identical token sequences) across `chain_attn_mode × graph_mode × fused-on/off`. Rocprof shows expected `moe_paro_rotate_in 190 → 180 (-10) calls/pass` but the staged kernel's launcher `hipMemsetAsync(barrier, 0, 8)` adds +10 launches in the `other` family. Net launches/pass `1011.55 → 1011.55` (0). Kernel time `17.315 → 17.407 ms/pass` (+0.5%, barrier spin overhead). Default `HIPENGINE_SHARED_EXPERT_FUSED_ROTATE=0`; kernel infra retained for a future keyed-barrier variant (tracked as M14.fuse.barrier in `docs/reference/MTP.md`). `performance_claim=false`. | [`fused-on`](results/2026-05-23-hipengine-mtp-verifier-rocprof-w7900-m13.b2-fusedon-rejected.json), [`baseline`](results/2026-05-23-hipengine-mtp-verifier-rocprof-w7900-m13.b2-fusedoff-baseline.json) | 2026-05-23 | Diagnostic/non-promoted. Lesson: any per-launch barrier reset (`hipMemsetAsync` etc.) cancels the dispatch saving unless the barrier mechanism is keyed/double-buffered. |
| MTP M13.B.1 fused rotate+selected_dual GEMV (rejected default-on) | `hip_gfx1100` | Suite: `HIPENGINE_MOE_FUSED_ROTATE=1 ... scripts/mtp-bench.py --mode hipengine-current --candidate-budgets 3 --runs 1 --max-tokens 64 --chain-attn-mode batched --graph-mode off`; rocprof via `scripts/mtp_verifier_rocprof.py --chain-attn-mode batched --decode-tokens 32 --candidate-budget 3` | All 9 prompts exact and IDENTICAL token sequences to fused-off baseline (Option-C LDS round-trip preserves bit-exactness). Launches/pass `1011.6 -> 971.6` (-40, -3.9%) as expected, but `moe_gate_up_dual_gemv` ms/pass `1.86 -> 14.21` (+664%) because the kernel re-does the full LDS rotation in every `(out_pack, row)` block; total kernel time `17.32 -> 29.76 ms/pass` (+71.8%); suite cycle cost `3.613 -> 3.658` (+1.2%). Default `HIPENGINE_MOE_FUSED_ROTATE=0`; kernel infra retained for a future HBM-staged variant (M14.fuse.1 / M13.B.3). `performance_claim=false`. | [`suite`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-m13.b1-fusedon-rejected.json), [`rocprof`](results/2026-05-23-hipengine-mtp-verifier-rocprof-w7900-m13.b1-fusedon-rejected.json) | 2026-05-23 | Diagnostic/non-promoted. Lesson: fuse cost model is `redundant_per_block_work × block_count` vs `launches_saved × launch_overhead`. For verifier shape (`out_packs ≈ 192`, top_k=8, B=3) the existing LDS-only design loses by ~30×; HBM-staged design is required. |
| MTP M13.B.0 verifier next_hidden write-through | `hip_gfx1100` | `HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=. python3 scripts/mtp-bench.py --mode hipengine-current --candidate-budgets 3 --runs 1 --max-tokens 64 --proposal-impl persistent_device --backend hip_gfx1100 --hip-arch gfx1100 --chain-attn-mode batched --graph-mode off --raw-root /tmp/m13b0/suite --out /tmp/m13b0/suite.json`; rocprof via `scripts/mtp_verifier_rocprof.py --backend hip_gfx1100 --chain-attn-mode batched --decode-tokens 32 --candidate-budget 3 --raw-root /tmp/m13b0/rocprof --out /tmp/m13b0/rocprof.json` | All 9 llama.cpp-compatible prompts exact. Suite cycle cost `3.716 -> 3.613` AR-token equivalents (-2.8%) vs M13.A baseline (W4 tileM=16); verifier rocprof launches/pass `1052 -> 1011.6` (-40.4, -3.8%), kernel time `17.38 -> 17.32 ms/pass` within noise, `runtime_copy` family `52 -> 12.6 calls/pass`. `performance_claim=false`. | [`suite`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-m13.b0.json), [`rocprof`](results/2026-05-23-hipengine-mtp-verifier-rocprof-w7900-m13.b0.json) | 2026-05-23 | Diagnostic/non-promoted. Wires `out=next_hidden` through `run_*_moe_*_layer_fp16` helpers + runner orchestrator so the final MoE combine writes straight into the trunk buffer instead of `scratch.moe_out` + D2D copy. Numerically identical to the prior path; 40 D2D `hipMemcpyAsync` launches/pass eliminated for the 40-layer Qwen3.5/3.6 trunk. Validated exact-AR at `chain_attn_mode` in {batched, c1_loop} and `graph_mode` in {off, auto, validate}. |
| MTP W4 small-B prefill tileM=16 | `hip_gfx1100` | `HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=. python3 scripts/mtp-bench.py --mode hipengine-current --candidate-budgets 3 --runs 1 --max-tokens 64 --proposal-impl persistent_device --backend hip_gfx1100 --hip-arch gfx1100 --chain-attn-mode batched --graph-mode off --raw-root /tmp/hipengine-mtp-w4tile16-default-suite --out /tmp/hipengine-mtp-w4tile16-default-suite.json`; rocprof via `scripts/mtp_verifier_rocprof.py --backend hip_gfx1100 --chain-attn-mode batched --decode-tokens 32 --candidate-budget 3` | All 9 llama.cpp-compatible prompts exact. Suite cycle cost `3.756 -> 3.716` AR-token equivalents (−1.1%) vs current M12.6c baseline; verifier rocprof kernel time `17.70 -> 17.38 ms/pass` with W4 prefill families `4.11 -> 3.75 ms/pass`. `performance_claim=false`. | [`suite`](results/2026-05-23-hipengine-mtp-bench-suite-w7900-w4-prefill-tilem16.json), [`rocprof`](results/2026-05-23-hipengine-mtp-verifier-rocprof-w7900-w4-prefill-tilem16.json) | 2026-05-23 | Diagnostic/non-promoted. Keeps exact WMMA prefill numerics; only changes default small-B prefill output tile from 32 to 16, reducing VGPR pressure (`80 -> 48`) and dual-prefill latency. |
| MTP prompt-suite exactness gate for M12.6 W4 safe-site mask | `hip_gfx1100` | Default: `python3 scripts/mtp-bench.py --mode hipengine-current --max-tokens 64 --candidate-budgets 3 --runs 1 --chain-attn-mode batched --graph-mode off`; off-control analogous with `HIPENGINE_W4_MULTI_ROW_PACK8=off` | All 9 llama.cpp-compatible prompts exact with the default M12.6 safe-site subset and with M12.6 disabled. Default safe subset improves one-run suite cycle cost `3.794 -> 3.742` AR-token equivalents vs off (`performance_claim=false`); full `SITES=all` remains risky and fails translation exactness. | [`default`](results/2026-05-22-hipengine-mtp-bench-suite-w7900-m12.6-prefill-dequant-default.json), [`off`](results/2026-05-22-hipengine-mtp-bench-suite-w7900-m12.6-off.json) | 2026-05-22 | Diagnostic/non-promoted. Historical M12.6 safe sites: `full_qk`, `linear_qkv_z`, `dense_gate_up`, `single_full_o`, `single_shared_down`, `single_dense_down`; current 2026-06-11 defaults also include `single_linear_out` and `single_full_v` after exact D32 gates. Full `SITES=all` remains risky without current-stack prompt-suite evidence. |
| DFlash native B+1 verifier warm-scratch speed gate | `hip_gfx1151` | Native: `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --verifier-mode native_bulk_bplus1 --hardware-gpu 'AMD RYZEN AI MAX+ 395 w/ Radeon 8060S' --max-prompts 1 --decode-tokens 8 --draft-budgets 1,2,4,8 --json /tmp/hipengine-verifier-speedgate-native-warmscratch-b1248-d8-clean.json`; serial control analogous with `--verifier-mode serial_in_place_single_slot` | Exact/finite rows for B={1,2,4,8}; GPU accept matches CPU oracle; warm scratch improves native verifier seconds from `0.332/0.404/0.524/0.881` to `0.231/0.264/0.387/0.619`, but serial fallback remains faster at `0.127/0.124/0.125/0.126`; `performance_claim=false` | [`2026-05-18-hipengine-dflash-verifier-warmscratch-speedgate-diagnostic.json`](results/2026-05-18-hipengine-dflash-verifier-warmscratch-speedgate-diagnostic.json) | 2026-05-18 | Diagnostic/non-promoted. Clean-tree artifact at `hipEngine@41ed27c`; keeping verifier-sized scratch live removes bulk↔c1 scratch churn and accept is queued before top-1 host readback, but native B+1 is still `1.8x–4.9x` slower than serial c=1, so task #30 remains open. |
| DFlash chain batched (true bulk) verifier speed gate | `hip_gfx1151` | Batched: `... --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --max-prompts 1 --decode-tokens 8 --draft-budgets 1,2,4,8 --json /tmp/hipengine-batched-speedgate.json`; c1_loop and serial controls analogous with `--full-attn-chain-mode c1_loop` and `--verifier-mode serial_in_place_single_slot` | Exact/finite rows for B={1,2,4,8} in all three modes; GPU accept matches CPU oracle in batched and c1_loop. Batched verifier seconds `0.268/0.268/0.373/0.645` vs c1_loop `0.247/0.289/0.398/0.621` vs serial `0.128/0.133/0.131/0.130`. Batched is 6-8% faster than c1_loop at B=2/4, neutral or +4-8% slower at B=1/8, and still 2.0-5.0x slower than serial across all B; `performance_claim=false` | [`2026-05-19-hipengine-dflash-chain-batched-vs-c1-loop-speedgate-diagnostic.json`](results/2026-05-19-hipengine-dflash-chain-batched-vs-c1-loop-speedgate-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. True batched chain full-attention verifier landed: one batched RMSNorm + rotate + QKV projection + multi-token RoPE + prompt-style K/V append + gated GQA prefill attention + batched O proj + post-norm + forced c=1 MoE per full-attention layer. Correctness equal to c1_loop and AR; speed slightly better at middle B but still loses to serial. Retained as infrastructure for DDTree where serial early-exit is structurally impossible. Task #30 remains open. |
| DDTree verifier E2E correctness smoke | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_tree_e2e_smoke.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --tree-shape {depth2_binary,chain_reduction,depth1_branch4}` | All three tree shapes pass finite_logits + gpu_accept_match_cpu + cpu_oracle_matches_verify_result. Root target_top1 is invariant across all three shapes (== 314 for the `code:quicksort_prefix` prompt), confirming the ancestor mask correctly isolates root-level attention from verifier rows. Single-cycle correctness only; multi-cycle decode + speed comparison covered by the next row | [`2026-05-19-hipengine-ddtree-verifier-e2e-smoke.json`](results/2026-05-19-hipengine-ddtree-verifier-e2e-smoke.json) | 2026-05-19 | Diagnostic/non-promoted. DDTree foundation landed: tree-aware GQA gate kernel + ancestor-mask metadata + per-row cache-slot disambiguation + verify_tree_bulk_and_commit + K/V commit compaction. `performance_claim=false`. |
| DDTree verifier (chain_as_tree) vs chain DFlash speed gate | `hip_gfx1151` | `... --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --tree-mode chain_as_tree --max-prompts 1 --decode-tokens 8 --draft-budgets 1,2,4,8 --json /tmp/hipengine-chainastree-speedgate.json`; chain c1_loop / chain batched / serial controls as in the row above | Exact/finite rows for B={1,2,4,8} in all four modes; GPU accept matches CPU oracle in tree mode. `chain_as_tree` verify seconds `0.252/0.268/0.354/0.633` vs chain batched `0.268/0.268/0.373/0.645` (-5.8% / equal / -5.3% / -1.9%, FASTER at B=1 and B=4) vs chain c1_loop `0.247/0.289/0.398/0.621` vs serial `0.128/0.133/0.131/0.130`. Tree-aware kernel adds NO meaningful overhead vs chain batched; still 2.0-4.9x slower than serial because B+1 per-cycle target compute is the bottleneck for the degenerate chain topology used here; `performance_claim=false` | [`2026-05-19-hipengine-ddtree-chain-as-tree-vs-chain-speedgate-diagnostic.json`](results/2026-05-19-hipengine-ddtree-chain-as-tree-vs-chain-speedgate-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. DDTree verifier path is correct, exact, and competitive with chain batched at the kernel level. Real speed win over serial requires a branching tree drafter (top-K expansion); current chain DFlash drafter only produces top-1 chains. |
| DDTree branching top-K K=2 speed gate | `hip_gfx1151` | Branching: `... --verifier-mode native_bulk_bplus1 --full-attn-chain-mode batched --tree-mode branching_topk --tree-top-k 2 --max-prompts 1 --decode-tokens 8 --draft-budgets 1,2,4,8 --json /tmp/hipengine-branching-topk-b1-2-4-8.json`; fresh serial / chain_c1_loop / chain_batched / chain_as_tree controls in comparison artifact | Exact/finite rows for B={1,2,4,8}; GPU accept matches CPU oracle. Branching tok/s `15.43/14.65/12.73/9.29` vs chain_c1_loop `13.38/13.64/11.97/7.93`, chain_batched `15.66/14.19/10.70/8.42`, chain_as_tree `15.61/13.93/12.07/8.47`, and serial `19.61/19.70/17.98/17.22`. Branching beats c1_loop at all B, beats chain_batched and chain_as_tree at B=2/4/8, accepts `5` draft tokens in `3` cycles at B=4/8 (hist `{1:1,2:2}`), and branch utilization accepted/active-node is `0.750/0.500/0.417/0.227`; still loses to serial for every B; `performance_claim=false` | [`speedgate`](results/2026-05-19-hipengine-ddtree-branching-topk-k2-speedgate-diagnostic.json), [`comparison`](results/2026-05-19-hipengine-ddtree-branching-topk-k2-vs-baselines-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. First real non-linear DDTree proposal path: row-wise drafter top-K (`K=2`) compiled into a balanced breadth-first tree (`parents=[-1,-1,0,1]` for B=4). Confirms branching improves accept/cycle enough to beat chain c1_loop and chain/tree baselines at middle/high B, but verifier row cost still blocks a serial win. |
| MTP chain readiness / shared-verifier contract | N/A (metadata-only) | Missing-tensor baseline: `python3 scripts/mtp_chain_e2e_bench.py --target-model /models/huggingface/hub/models--shisa-ai--Qwen3.6-35B-A3B-PARO-full4096-e5-packed/snapshots/501ef8635e5cfb5a7497d232358ca8d1afc0c66e --draft-budgets 1,2,3 --json /tmp/hipengine-mtp-readiness.json`; assembled artifact: `python3 scripts/assemble_paro_mtp_bf16.py --target-model .../501ef8635e5cfb5a7497d232358ca8d1afc0c66e --mtp-source .../Qwen3.6-35B-A3B-FP8/.../mtp.safetensors --output /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --overwrite`, then `python3 scripts/mtp_chain_e2e_bench.py --target-model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --draft-budgets 1,2,3,5 --json /tmp/hipengine-mtp-paro-bf16-readiness.json` | Original packed PARO target has `0/19` expected `mtp.*` tensors. A local PARO+MTP-BF16 artifact now validates `19/19`: trunk is reused, `mtp-bf16.safetensors` is generated from Qwen FP8 MTP by dequantizing FP8 block-128 projections/experts to BF16 and fusing expert gate/up tensors. Readiness status is now `blocked_native_mtp_proposal_kernels_not_ported`: model artifact is ready, native MTP proposal kernels are still needed. `performance_claim=false` | [`missing`](results/2026-05-19-hipengine-mtp-chain-readiness-missing-tensors-diagnostic.json), [`assembly`](results/2026-05-19-hipengine-qwen36-paro-mtp-bf16-assembly-diagnostic.json) | 2026-05-19 | Diagnostic/blocked-on-kernels. Landed provider-neutral chain compiler plus MTP metadata/loading/provider shell; assembled local `/models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16` so the next blocker is proposal execution, not missing weights. |
| MTP native recursive B=2 proposal-chain smoke | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_native_decode_step_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --root-token 151646 --root-position 0 --draft-budget 2 --torch-compare --json /tmp/hipengine-mtp-native-chain-b2.json` | Recursive native MTP proposal path produces the same candidate chain as the torch-reference path (`[12,4773]`) with finite torch logits. Verifier-facing metadata is candidate-only `DraftBatch` with `candidate_tokens=[12,4773]`; `TargetVerifyBatch` rows are `[root,d1,d2]` with parent rows `[-1,0,1]`, positions `[0,1,2]`, and all rows active. `performance_claim=false`; diagnostic native time `0.0163s` is not promoted because the harness still host-orchestrates selected expert ids and uses synthetic target hidden. | [`B=1`](results/2026-05-19-hipengine-mtp-native-decode-step-smoke-diagnostic.json), [`B=2`](results/2026-05-19-hipengine-mtp-native-chain-b2-smoke-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. Adds MTP-specific native helper kernels for zero-centered RMSNorm, q/gate split, BF16 gate multiply, router softmax, MoE accumulation, and FP32-to-BF16 finalization; reuses existing BF16 dense/QKV/GQA/lm-head kernels. Remaining work: device-side/production expert dispatch and real captured target hidden from `Qwen35ParoResidentSession`. |
| MTP native B=2 proposal-chain smoke with target-session hidden | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_native_decode_step_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --root-token 151646 --root-position 0 --draft-budget 2 --target-hidden-source target_session --target-backend hip_gfx1151 --torch-compare --json /tmp/hipengine-mtp-native-chain-b2-target-hidden.json` | Native MTP proposal consumes a BF16 hidden row captured from `Qwen35ParoResidentSession.step_with_hidden_taps`; native candidate chain `[27399,220]` matches torch reference exactly. Verifier-facing metadata remains candidate-only `DraftBatch(candidate_tokens=[27399,220])`; `TargetVerifyBatch` rows are `[root,d1,d2]` with parent rows `[-1,0,1]`. `performance_claim=false`; diagnostic proposal time `0.0162s` excludes target-session build and is not promoted. | [`2026-05-19-hipengine-mtp-native-chain-b2-target-hidden-smoke-diagnostic.json`](results/2026-05-19-hipengine-mtp-native-chain-b2-target-hidden-smoke-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. Closes the synthetic-hidden gap for the native proposal smoke; remaining work is shared-verifier E2E wiring, correct prompt/MTP prefill alignment, and device-side/production expert dispatch before Task #40 speed/acceptance. |
| MTP native proposal -> shared verifier E2E smoke | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_chain_e2e_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --prompt-tokens 151646 --decode-tokens 3 --candidate-budget 2 --backend hip_gfx1151 --chain-attn-mode c1_loop --json /tmp/hipengine-mtp-chain-e2e-smoke.json` | Native MTP proposal rows reached `Qwen35ParoResidentSession.verify_chain_bulk_and_commit`; output matched exact AR for 3 tokens (`[180184,148897,205222]`). Accepted draft lengths were `[0,0]` so this is not an acceptance win. `performance_claim=false`; diagnostic timings are non-promoted because proposal hidden rows are copied D2H and MTP weights are reloaded per proposal call. | [`2026-05-19-hipengine-mtp-chain-e2e-shared-verifier-smoke-diagnostic.json`](results/2026-05-19-hipengine-mtp-chain-e2e-shared-verifier-smoke-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. Establishes real shared-verifier wiring; next work is persistent native MTP provider state/cache and prompt/MTP prefill alignment to improve acceptance and remove D2H/reload overhead. |
| MTP persistent native provider B=5 shared-verifier diagnostic | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_chain_e2e_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --prompt-tokens <stable/code:quicksort_prefix ids> --decode-tokens 8 --candidate-budget 5 --proposal-impl persistent_device --backend hip_gfx1151 --chain-attn-mode c1_loop --json /tmp/hipengine-mtp-chain-e2e-persistent-b5-stable1-final.json` | Persistent native MTP provider keeps weights/cache resident and target hidden on device. Exact AR matched for 8 tokens and MTP accepted all proposed draft tokens (`accepted_lengths=[5,1]`, acceptance rate 100%). It still loses: decode `31.34 tok/s` vs AR `52.98 tok/s` (`0.59x`), with `verify_seconds=0.2125` and proposal decode-update `0.0142s`. | [`2026-05-19-hipengine-mtp-persistent-b5-shared-verifier-diagnostic.json`](results/2026-05-19-hipengine-mtp-persistent-b5-shared-verifier-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. Acceptance is solved on this prompt, but current bulk verifier is slower than serial AR and selected expert dispatch remains host-orchestrated; continue optimizing before any speed claim. |
| MTP persistent native provider B=2 shared-verifier diagnostic | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_chain_e2e_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --prompt-tokens <stable/code:quicksort_prefix ids> --decode-tokens 8 --candidate-budget 2 --proposal-impl persistent_device --backend hip_gfx1151 --chain-attn-mode c1_loop --json /tmp/hipengine-mtp-persistent-b2-diagnostic.json` | Persistent native MTP provider B=2 (llama.cpp MTP-2 baseline equivalent). Exact AR matched for 8 tokens and MTP accepted all proposed draft tokens (`accepted_lengths=[2,2,1]`, acceptance rate 100%). Still loses badly: decode `32.07 tok/s` vs AR `59.71 tok/s` (`0.54x`), with `verify_seconds=0.205` dominating `proposal_decode_update_seconds=0.029`. Each verifier pass averages ~68 ms while each AR pass is ~17 ms; 3 verifier passes for 8 tokens costs more than 8 AR passes. | [`2026-05-19-hipengine-mtp-persistent-b2-shared-verifier-diagnostic.json`](results/2026-05-19-hipengine-mtp-persistent-b2-shared-verifier-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. Even with perfect acceptance at B=2, the bulk verifier per-pass overhead is ~4× a single AR pass. Graph capture or fused verifier layers needed before any speed claim. |
| MTP persistent native provider B=3 shared-verifier diagnostic | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_chain_e2e_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --prompt-tokens <stable/code:quicksort_prefix ids> --decode-tokens 8 --candidate-budget 3 --proposal-impl persistent_device --backend hip_gfx1151 --chain-attn-mode c1_loop --json /tmp/hipengine-mtp-persistent-b3-diagnostic.json` | Persistent native MTP provider B=3 (llama.cpp MTP-3 baseline equivalent). Exact AR matched for 8 tokens and MTP accepted all proposed draft tokens (`accepted_lengths=[3,3]`, acceptance rate 100%). Closer to AR but still loses: decode `39.45 tok/s` vs AR `45.14 tok/s` (`0.87x`), with `verify_seconds=0.154` dominating `proposal_decode_update_seconds=0.015`. Each verifier pass averages ~77 ms for B=3 rows while each AR pass is ~22 ms; 2 verifier passes for 6 tokens is still more expensive than 6 AR passes individually. | [`2026-05-19-hipengine-mtp-persistent-b3-shared-verifier-diagnostic.json`](results/2026-05-19-hipengine-mtp-persistent-b3-shared-verifier-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. Higher B with perfect acceptance improves the ratio (0.87x vs 0.54x at B=2), but verifier per-pass cost still blocks a win. Graph capture or fused verifier layers needed. |
| MTP batched verifier skip-current proposer restore (M12 loop iter 15) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_verifier_economics.py --prompt-tokens-file /tmp/quicksort-prompt-tokens.txt --decode-tokens 32 --candidate-budgets 3 --runs 1 --chain-attn-mode batched --graph-mode off --raw-root /tmp/hipengine-multiloop-m12-batched-c3-raw --out /tmp/hipengine-multiloop-m12-batched-c3.json` | Skipped redundant `NativeMtpChainProposer.restore_state()` in the proposal-update harness when the live proposer state already equals the needed snapshot (`accepted >= active_budget - 1`). Exact-AR-match preserved. Single-run batched B=3 loop metric improved **3.643 → 2.826 AR-token equivalents** (−22.4%) vs previous kept iter and **5.544 → 2.826** (−49.0%) vs loop baseline. `performance_claim=false`: low-confidence diagnostic only; cycle wall was not lower than iter 10 and target remains `C_3 <= 2.0` with repeated-run confirmation. | [`2026-05-21-hipengine-mtp-m12-batched-skip-current-restore.json`](results/2026-05-21-hipengine-mtp-m12-batched-skip-current-restore.json) | 2026-05-21 | Diagnostic/non-promoted. Harness/proposal-update cleanup; no target-verifier kernel math change. |
| MTP batched verifier shared-expert kind cache (M12 loop iter 10) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_verifier_economics.py --prompt-tokens-file /tmp/quicksort-prompt-tokens.txt --decode-tokens 32 --candidate-budgets 3 --runs 1 --chain-attn-mode batched --graph-mode off --raw-root /tmp/hipengine-multiloop-m12-batched-c3-raw --out /tmp/hipengine-multiloop-m12-batched-c3.json` | Cached each layer's shared-expert implementation kind in `Qwen35ParoDecodeState.__init__`, removing repeated normalized-name dict probes from verifier MoE dispatch. Exact-AR-match preserved. Batched B=3 cycle cost improved **3.777 → 3.643 AR-token equivalents** (−3.6%) vs previous kept iter and **5.544 → 3.643** (−34.3%) vs loop baseline. This is a retained diagnostic improvement, not a final speed row; target remains `C_3 <= 2.0`. | [`2026-05-21-hipengine-mtp-m12-batched-shared-kind-cache.json`](results/2026-05-21-hipengine-mtp-m12-batched-shared-kind-cache.json) | 2026-05-21 | Diagnostic/non-promoted. Host/orchestration cleanup; no kernel math change. |
| MTP batched verifier full-attn shared-expert GEMV (M12 loop iter 8) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_verifier_economics.py --prompt-tokens-file /tmp/quicksort-prompt-tokens.txt --decode-tokens 32 --candidate-budgets 3 --runs 1 --chain-attn-mode batched --graph-mode off --raw-root /tmp/hipengine-multiloop-m12-batched-c3-raw --out /tmp/hipengine-multiloop-m12-batched-c3.json` | Batched-mode-specific safe W4 shared-expert routing: use decode-shaped GEMV only for `full_attention` layers at `tokens <= HIPENGINE_SMALL_BATCH_DECODE_THRESHOLD`; keep linear-attention layers on the legacy prefill path. Exact-AR-match preserved. Batched B=3 cycle cost improved **4.083 → 3.777 AR-token equivalents** (−7.5%) vs previous kept iter and **5.544 → 3.777** (−31.9%) vs loop baseline. This is a retained diagnostic improvement, not a final speed row; target remains `C_3 <= 2.0`. | [`2026-05-21-hipengine-mtp-m12-batched-fullattn-shared-gemv.json`](results/2026-05-21-hipengine-mtp-m12-batched-fullattn-shared-gemv.json) | 2026-05-21 | Diagnostic/non-promoted. First all-layer small-batch GEMV attempt was exact but slower; this full-attention-only gate is the retained variant. |
| MTP batched verifier GPU-accept default (M12 loop iter 4) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_verifier_economics.py --prompt-tokens-file /tmp/quicksort-prompt-tokens.txt --decode-tokens 32 --candidate-budgets 3 --runs 1 --chain-attn-mode batched --graph-mode off --raw-root /tmp/hipengine-multiloop-m12-batched-c3-raw --out /tmp/hipengine-multiloop-m12-batched-c3.json` | Defaulted verifier accept to the existing GPU accept-summary path (`HIPENGINE_VERIFY_GPU_ACCEPT=0` restores the CPU-oracle/top1-read path; `=validate` cross-checks). Exact-AR-match preserved. Batched B=3 cycle cost improved **5.544 → 4.083 AR-token equivalents** (−26.4%) on the multiloop verify command. This is a retained diagnostic improvement, not a final speed row; target remains `C_3 <= 2.0`. Validate-mode smoke: B=3 batched 16-token decode exact AR true, accepted `[3,3,2,0,2]`. | [`2026-05-21-hipengine-mtp-m12-batched-gpu-accept-default.json`](results/2026-05-21-hipengine-mtp-m12-batched-gpu-accept-default.json) | 2026-05-21 | Diagnostic/non-promoted. First kept iteration in `m12-batched/run-20260521-060831`. Two preceding variants were rejected: shared/dense small-batch GEMV routing and hybrid batched+decode attention both exact but slower. |
| MTP verifier economics sweep (M12.0) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_verifier_economics.py --prompt-tokens-file /tmp/quicksort-prompt-tokens.txt --decode-tokens 32 --candidate-budgets 1,2,3,5 --runs 1 --raw-root /tmp/hipengine-mtp-economics-m12-b1-b5 --out benchmarks/results/2026-05-21-hipengine-mtp-verifier-economics-m12.json` | Exact-AR-match passed for B={1,2,3,5}. New active metric is verifier cycle cost in AR-token equivalents: B=1 **3.20**, B=2 **4.96**, B=3 **4.33**, B=5 **6.87**. Corresponding MTP/AR ratios: 0.489 / 0.451 / 0.557 / 0.416; avg visible tokens/cycle: 1.55 / 2.21 / 2.38 / 2.82. Perfect-accept ceilings are still below 1× for all measured B (0.63× / 0.61× / 0.92× / 0.87×), proving the current verifier loop is not llama.cpp-shaped. `performance_claim=false`; this is the M12 planning baseline and supersedes M7/M9 as the top-level roadmap metric. | [`2026-05-21-hipengine-mtp-verifier-economics-m12.json`](results/2026-05-21-hipengine-mtp-verifier-economics-m12.json) | 2026-05-21 | Diagnostic/non-promoted. MTP can only beat AR when `avg_visible_tokens_per_cycle > cycle_cost_ar_tokens`; llama.cpp-like small-B MTP implies ~2 AR-token-equivalent cycle cost. Next work is M12.1 per-cycle timeline split, then small-B full-attention / lm-head / selected-expert verifier primitives. |
| MTP small-batch dispatch split (M7.C.6) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_SMALL_BATCH_DECODE_THRESHOLD=7 PYTHONPATH=. python3 scripts/mtp_chain_e2e_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --prompt-tokens <stable/code:quicksort_prefix ids> --decode-tokens 32 --candidate-budget 3 --proposal-impl persistent_device --backend hip_gfx1151 --chain-attn-mode c1_loop --json /tmp/hipengine-mtp-m7c6.json` (3 runs each at threshold=1 vs threshold=7) | Replaced the dual-GEMV multi-token path at `project_full_attention_qkv_fp16` and `project_linear_attention_qkv_z_fp16` with two single GEMVs writing the views’ backing pointers directly, mirroring the bf16 sibling at `project_linear_attention_qkv_z_bf16` line 1075+. **MTP decode tok/s 23.96 → 27.74 (+15.8%)**, MTP/AR ratio 0.457 → 0.524 (+14.7% relative). Exact AR match preserved on the quicksort fixture at B=3 (24-tok decode `accepted=[3,3,2,0,2,0,0,1,3]` identical to baseline) and on B=5 (24-tok decode `accepted=[5,4,0,2,0,0,1,4]` identical to baseline). Kernel-level: 30 `awq_fusedw4_prefill_dual_fp16` calls/pass replaced by ~70 `gemv_awq_pack8_transposed_fp16` calls/pass; per-pass kernel time delta within run-to-run noise (~+1 ms), wall-time improvement dominated by cache warmth + better-shaped dispatch. `performance_claim=true` (15.8% MTP tok/s); not promoted to “MTP beats AR” — still 0.52× AR. | [`2026-05-21-hipengine-mtp-m7c6-small-batch-dispatch-split.json`](results/2026-05-21-hipengine-mtp-m7c6-small-batch-dispatch-split.json) | 2026-05-21 | Diagnostic with retained performance claim. Architectural fix only — small-batch dispatch now correctly avoids the dual-GEMV row-stride aliasing bug that the bf16 sibling already documented. Unblocks future small-batch tuning via `_small_batch_decode_threshold()` env override. M7 phase reach revised to ~1 ms kernel + ~4 ms wall (was 6–8 ms kernel) — prefill kernels at 4 tokens are less wasteful than originally projected. |
| MTP chain linear-attention t-loop verifier diagnostic | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 PYTHONPATH=. python3 scripts/mtp_chain_e2e_smoke.py --model /models/hipengine/Qwen3.6-35B-A3B-PARO-full4096-e5-packed-MTP-BF16 --prompt-tokens <stable/code:quicksort_prefix ids> --decode-tokens 8 --candidate-budget 5 --proposal-impl persistent_device --backend hip_gfx1151 --chain-attn-mode c1_loop --json /tmp/hipengine-mtp-chain-tloop-b5-d8-final.json` | Exact AR matched for 8 tokens, `accepted_lengths=[5,1]`, and verifier trace used `linear_attn_mode=chain_tloop` for both cycles. MTP still loses: decode `33.13 tok/s` vs AR `52.63 tok/s` (`0.63x`), with `verify_seconds=0.1977` and proposal decode-update `0.0148s`. | [`2026-05-19-hipengine-mtp-chain-linear-tloop-b5-diagnostic.json`](results/2026-05-19-hipengine-mtp-chain-linear-tloop-b5-diagnostic.json) | 2026-05-19 | Diagnostic/non-promoted. Single-chain linear verifier avoids parent-state global reloads and materializes row states for exact partial-accept commits; remaining blocker is overall target-verifier launch/row cost, not acceptance. |
| DFlash drafter QKV fusion smoke | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --verifier-mode native_bulk_bplus1 --drafter-fusion qkv --hardware-gpu 'AMD RYZEN AI MAX+ 395 w/ Radeon 8060S' --max-prompts 1 --decode-tokens 16 --draft-budgets 4 --json benchmarks/results/2026-05-18-hipengine-dflash-drafter-qkv-fusion-diagnostic.json` | 1 row, 16 decode tokens, same-session AR exact equality, finite logits, and GPU accept summary matching CPU oracle; fused Q/K/V projection ran 80 times; AR `64.46 tok/s`, DFlash `7.85 tok/s` (`0.122x`, `-87.8%` vs AR), drafter `69.6 ms/call`, `performance_claim=false` | [`2026-05-18-hipengine-dflash-drafter-qkv-fusion-diagnostic.json`](results/2026-05-18-hipengine-dflash-drafter-qkv-fusion-diagnostic.json) | 2026-05-18 | Diagnostic/non-promoted. Clean-tree artifact at `hipEngine@5aa4607`; qkv fusion is bit-exact vs unfused GPU in `scripts/dflash_qkv_fusion_correctness.py` and rocprofv3 confirms `dflash_qkv_proj_bf16_mixed_kernel`, but drafter time is neutral vs no-fusion nativebulk (`69.6` vs `68.9 ms/call`), so fusion stays opt-in. |
| DFlash drafter HIP graph capture validate smoke | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --verifier-mode native_bulk_bplus1 --drafter-graph validate --hardware-gpu 'AMD RYZEN AI MAX+ 395 w/ Radeon 8060S' --max-prompts 1 --decode-tokens 16 --draft-budgets 4 --json benchmarks/results/2026-05-18-hipengine-dflash-drafter-graph-validate-diagnostic.json` | 1 row, 16 decode tokens, same-session AR exact equality, finite logits, and GPU accept summary matching CPU oracle; drafter graph capture replay matched direct candidates for all 10 propose calls; no cache-hit replay because exact `context_tokens` buckets changed every cycle; AR `61.97 tok/s`, DFlash `6.04 tok/s` (`0.097x`, `-90.3%` vs AR), drafter `133.8 ms/call`, `performance_claim=false` | [`2026-05-18-hipengine-dflash-drafter-graph-validate-diagnostic.json`](results/2026-05-18-hipengine-dflash-drafter-graph-validate-diagnostic.json) | 2026-05-18 | Diagnostic/non-promoted. Clean-tree artifact at `hipEngine@6e65c48`; exact-context graph capture is correct (`validation_passed=true`, `replay_steps=10`) but slower than no-graph nativebulk (`68.9 ms/call`) because decode has no graph bucket reuse. Next step is context-bucket-safe kernels or fusion, not exact-context capture. |
| DFlash full-model chain E2E smoke (native B+1 verifier) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --verifier-mode native_bulk_bplus1 --hardware-gpu 'AMD RYZEN AI MAX+ 395 w/ Radeon 8060S' --max-prompts 1 --decode-tokens 16 --draft-budgets 4 --json benchmarks/results/2026-05-18-hipengine-dflash-chain-full-model-e2e-nativebulk-diagnostic.json` | 1 row, 16 decode tokens, same-session AR exact equality, finite logits, and GPU accept summary matching CPU oracle; 10 native B+1 verifier forwards plus 1 serial tail step; accepted `5/34`; AR `64.60 tok/s`, DFlash `8.00 tok/s` (`0.124x`, `-87.6%` vs AR), fixed verifier rows `51`, `performance_claim=false` | [`2026-05-18-hipengine-dflash-chain-full-model-e2e-nativebulk-diagnostic.json`](results/2026-05-18-hipengine-dflash-chain-full-model-e2e-nativebulk-diagnostic.json) | 2026-05-18 | Diagnostic/non-promoted. Clean-tree artifact at `hipEngine@6892049`; default verifier is now `native_bulk_bplus1` with serial fallback. Native verifier is correct but slower than the Phase A+B+C serial diagnostic, so promotion remains blocked on graph/fusion/tiny-row verifier optimization. |
| DFlash full-model chain E2E smoke (Phase A+B+C) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --hardware-gpu 'AMD RYZEN AI MAX+ 395 w/ Radeon 8060S' --max-prompts 1 --decode-tokens 16 --draft-budgets 4 --json /tmp/hipengine-dflash-chain-e2e-phaseABC-regenerated.json` | 1 row, 16 decode tokens, same-session AR exact equality and finite logits; 9 cycles, accepted `6/30`; AR `64.18 tok/s`, DFlash `18.53 tok/s` (`0.289x`, `-71.1%` vs AR), verify rows/output `2.5`, `performance_claim=false` | [`2026-05-18-hipengine-dflash-chain-full-model-e2e-phaseABC-diagnostic.json`](results/2026-05-18-hipengine-dflash-chain-full-model-e2e-phaseABC-diagnostic.json) | 2026-05-18 | Diagnostic/non-promoted. Clean-tree artifact at `hipEngine@97204d1`; single-slot in-place verifier + append-only `projected_context_norm` cache + append-only per-layer rotated K/V context cache.  Drafter `~68 ms/call` (median, sync mode) vs `~95-100 ms/call` for rope-fix baseline. |
| DFlash full-model chain E2E smoke (rope-theta fixed) | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --max-prompts 1 --decode-tokens 4 --draft-budgets 4 --json /tmp/hipengine-dflash-chain-e2e-rope-fix.json` | 1 row, 4 decode tokens, same-session AR exact equality and finite logits; acceptance hist `{0:1,1:1}`; AR `64.228 tok/s`, DFlash `15.509 tok/s` (`0.241x`), verify rows/output `2.0`, `performance_claim=false` | [`2026-05-18-hipengine-dflash-chain-full-model-e2e-rope-fix-diagnostic.json`](results/2026-05-18-hipengine-dflash-chain-full-model-e2e-rope-fix-diagnostic.json) | 2026-05-18 | Superseded by Phase A+B+C diagnostic above; kept for historical comparison.  Used `serial_branch_state_copy` verifier and full-context drafter rebuild per cycle. |
| DFlash full-model chain E2E smoke | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_e2e_bench.py --backend hip_gfx1151 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --max-prompts 1 --decode-tokens 2 --draft-budgets 1 --json /tmp/hipengine-dflash-chain-e2e-smoke.json` | 1 row, 2 decode tokens, same-session AR exact equality and finite logits; AR `66.081 tok/s`, DFlash `16.761 tok/s` (`0.254x`), verify rows/output `1.5`, `performance_claim=false` | [`2026-05-18-hipengine-dflash-chain-full-model-e2e-smoke-diagnostic.json`](results/2026-05-18-hipengine-dflash-chain-full-model-e2e-smoke-diagnostic.json) | 2026-05-18 | Superseded diagnostic that used a hard-coded drafter RoPE theta; kept for historical comparison. Prompt fixture now covers code/general/multilingual rows. |
| DFlash verify graph buckets | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_verify_graph_capture_smoke.py --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --json benchmarks/results/2026-05-18-hipengine-dflash-verify-graph-buckets-diagnostic.json` | Captured fixed-address replay buckets for N={2,4,8} match direct mode exactly; rare page bucket falls back to direct semantics; `performance_claim=false` | [`2026-05-18-hipengine-dflash-verify-graph-buckets-diagnostic.json`](results/2026-05-18-hipengine-dflash-verify-graph-buckets-diagnostic.json) | 2026-05-18 | Diagnostic graph-bucket validation; records bucket keys, replay steps, fixed buffer addresses/fingerprints, direct/replay output fingerprints, and fallback reason. |
| DFlash chain gfx1151 correctness/benchmark schema sweep | `hip_gfx1151` | `HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt python3 scripts/dflash_chain_bench.py --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --json benchmarks/results/2026-05-18-hipengine-dflash-chain-gfx1151-correctness-diagnostic.json` | 30 rows (code-promotion first, robustness second), budgets `N={2,4,8}`, exact same-session AR equality and GPU accept/commit-copy parity; `performance_claim=false` | [`2026-05-18-hipengine-dflash-chain-gfx1151-correctness-diagnostic.json`](results/2026-05-18-hipengine-dflash-chain-gfx1151-correctness-diagnostic.json) | 2026-05-18 | Diagnostic schema/acceptance sweep only; deterministic finite fixture logits, graph `not_captured`, full-logit readbacks `0`, no row promoted because this is not full-model throughput. |
| P9.H1 qwen35moe GGUF fast-path safety correctness gate | `hip_gfx1100` | `HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt PYTHONPATH=. python3 scripts/qwen35_gguf_p9_e2e_correctness.py --fixture tests/fixtures/gguf/qwen36_35b_a3b_q4km_p9_e2e.json --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --json benchmarks/results/2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_h1-fastpath-safety-correctness-accepted.json` | `status=accepted`, KL `0.0`, top-1 `100%`, deterministic candidate tails and finite final logits over 512/128×3; candidate requested WMMA+GEMV but safety gate forced `effective_wmma_prefill=false`, `effective_gemv_decode=false` | [`2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_h1-fastpath-safety-correctness-accepted.json`](results/2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_h1-fastpath-safety-correctness-accepted.json) | 2026-05-19 | Correctness fallback only, not a WMMA/GEMV perf claim. Set `HIPENGINE_GGUF_ALLOW_UNSAFE_QWEN35MOE_FASTPATHS=1` only for kernel R&D; accepted throughput rows need `effective_* = true` after #50/#51. |
| P9.H2 qwen35moe GGUF decode repack design | `hip_gfx1100` | design artifact from `/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` tensor inventory plus P9.B7 rocprof evidence | `status=design_retained`, `performance_claim=false`; replacement T16 layouts selected for Q4 gate/up, Q5/Q6 down, and Q8 dense/shared projections; estimated persistent delta `~+0.457 GiB`, expected tracked 512/128 peak `~21.34 GiB`, raw+packed duplication rejected | [`2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_h2-decode-repack-design.json`](results/2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_h2-decode-repack-design.json) | 2026-05-19 | Implementation acceptance: P9.E2 passes with effective fast paths true, 512/128 graph decode median `>=95 tok/s`, and rocprof decode trace shows T16 kernels dominate with legacy `prefill_out` absent except documented Q6_K lm-head fallback. |
| P9.C14 qwen35moe GGUF Q4T16 selected-dual WMMA prototype | `hip_gfx1100` | `PYTHONPATH=. python3 -m pytest tests/test_gguf_q4_k_tile16_repack.py tests/test_gguf_q4_k_t16_selected_wmma_prefill.py tests/test_gguf_q4_k_selected_wmma_prefill.py -q --tb=short`; rocprof smoke command and replay microbench in artifact | `status=accepted_prototype_diagnostic`, `performance_claim=false`; synthetic BF16/FP16 selected-MoE fixtures pass vs CPU GGUF Q4_K reference (`28 passed` adjacent bundle); rocprof saw `gguf_q4_k_t16_selected_dual_wmma_prefill_compact32_kernel<unsigned short>` with `VGPR=64`, `SGPR=128`, `Scratch=0`, one dispatch; first-layer replay measured raw `5.274 ms` vs Q4T16 `3.897 ms` (`-26.1%`) under unsafe R&D opt-in only | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c14-q4t16-selected-wmma-prototype.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c14-q4t16-selected-wmma-prototype.json) | 2026-05-20 | Prototype only: `296 MiB` transient Q4T16 gate+up buffers for layer 0, not wired into default runtime or P9.E2 acceptance. #46 must integrate/tune before #27/#51 can use this path. |
| P9.E2 qwen35moe GGUF unsafe WMMA+GEMV E2E fixture gate | `hip_gfx1100` | same command before P9.H1 safety gate | `status=rejected_correctness`; full 512/128×3 candidate tails deterministic and final logits finite, but KL `5.993` and top-1 `5.43%` fail the `0.05`/`90%` gate; first mismatch is prefill row `128449 -> 59639` | [`2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_e2-e2e-correctness-rejected.json`](results/2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_e2-e2e-correctness-rejected.json) | 2026-05-19 | Historical rejected unsafe opt-in evidence that motivated #49. Dependent P9.A3/P9.B7 performance rows remain blocked until repacked fast paths pass this gate with effective opt-ins enabled. |
| Qwen3.5/PARO decode graph replay fixture gate | `hip_gfx1100` | `python3 scripts/qwen35_decode_graph_fixture_gate.py --fixture fixtures/qwen35_paro/parent_512_32_seed1234.json --max-layers 40 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build --attn-aotriton-min-tokens 512 --json /tmp/task20-decode-graph-fixture-gate.json` | `passed=true`, graph IDs match eager and fixture, final KL `0`, final top-1 match | [`2026-05-16-hipengine-qwen35-decode-graph-replay-diagnostic.json`](results/2026-05-16-hipengine-qwen35-decode-graph-replay-diagnostic.json) | 2026-05-16 | Correctness gate only; generated IDs are recorded on device inside replay. |
| Qwen3.5 GGUF public `LLM.generate()` fixture gate | `hip_gfx1100` | `HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt PYTHONPATH=. python3 scripts/qwen35_gguf_e2e_correctness.py --fixture <fixture>` for Q4_K_M/Q8_0/Q4_1/UD-Q4_K_XL | all four fixtures `passed=true`, `torch_loaded_by_generate=false`; Q4_K_M outputs `[' 1.\n\n', ' 1.\n\n']` IDs `[220,16,13,271]`; Q8_0/Q4_1/UD-Q4_K_XL outputs `[' 1.\n', ' 1.\n']` IDs `[220,16,13,198]`; public path uses resident prefill plus decode graph replay/GPU sampling | [`profile`](results/2026-05-16-hipengine-gguf-qwen35-e2e-correctness-diagnostic.json), [`resident`](results/2026-05-17-hipengine-gguf-resident-session-diagnostic.json), [`gpu-full-attn`](results/2026-05-17-hipengine-gguf-full-attn-gpu-prelude-diagnostic.json), [`aotriton-layer`](results/2026-05-17-hipengine-gguf-aotriton-v3-prefill-diagnostic.json), [`prefill-proj`](results/2026-05-17-hipengine-gguf-prefill-projection-diagnostic.json), [`decode-graph`](results/2026-05-17-hipengine-gguf-decode-graph-replay-diagnostic.json), [`local-quants`](results/2026-05-17-hipengine-gguf-local-quant-coverage-diagnostic.json) | 2026-05-17 | Correctness gate only; Q8_0 uses native raw embedding/projection, while Q4_1/F16/IQ4_XS use explicitly named dense-BF16 fallbacks. Q4_K_M throughput is superseded by the accepted bulk-prefill rows above; other local-quant fixtures remain correctness-only. |
| GGUF rows>1 prefill projection kernels | `hip_gfx1100` | `HIPENGINE_COMPILER_VERSION_FILE=/tmp/hipengine-hipcc-version.txt PYTHONPATH=. python3 scripts/gguf_prefill_projection_smoke.py --rows 4 --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached-build` | Q4_K pack8 + raw Q8_0/Q5_K/Q6_K BF16→F32/FP16/BF16 all pass vs CPU refs with `worst_max_abs=0.0`; rocprof confirms `gguf_q4_k_pack8_prefill_out_kernel` and `gguf_k_prefill_out_kernel` | [`2026-05-17-hipengine-gguf-prefill-projection-diagnostic.json`](results/2026-05-17-hipengine-gguf-prefill-projection-diagnostic.json) | 2026-05-17 | Kernel correctness/profiler smoke only; measured-equivalent row-grid prefill surfaces, no throughput claim. |
| Qwen3.5/PARO native single-request prefill fixture gate | `hip_gfx1100` | `python3 scripts/qwen35_native_prefill_fixture_gate.py --model /models/huggingface/hub/models--z-lab--Qwen3.5-35B-A3B-PARO/snapshots/dca2736e88e9f70855128fc81a8e918043a163cd --fixture fixtures/qwen35_paro/parent_512_32_seed1234.json --max-layers 40 --json benchmarks/results/2026-05-15-hipengine-qwen35-native-prefill-full-single-request-accepted.json` | `passed=true`, `max_kl=0.0168`, `top1=100%`, fixture IDs match | [`2026-05-15-hipengine-qwen35-native-prefill-full-single-request-accepted.json`](results/2026-05-15-hipengine-qwen35-native-prefill-full-single-request-accepted.json) | 2026-05-15 | Correctness gate only; native prefill timing is diagnostic and not a promoted throughput row. |
| Qwen3.5/PARO segment-aware linear-attn prefill kernels | `hip_gfx1100` | `python3 scripts/smoke.py --mode qwen35-linear-attn-segments-hip --compiler-version-file /tmp/hipengine-hipcc-version.txt` | conv/state max abs `1.86e-09/0`, GDN/state max abs `1.86e-09/9.31e-10`; profiler confirms segment kernels launched | [`2026-05-15-hipengine-qwen35-linear-attn-segment-prefill-accepted.json`](results/2026-05-15-hipengine-qwen35-linear-attn-segment-prefill-accepted.json) | 2026-05-15 | Kernel correctness/profiler smoke only; no throughput claim. |
| Qwen3.5/PARO varlen full-attn prefill kernel | `hip_gfx1100` | `python3 scripts/smoke.py --mode qwen35-paged-attn-prefill-varlen-hip --compiler-version-file /tmp/hipengine-hipcc-version.txt` | `varlen_prefill_gate_fp16_max_abs=0`, mismatch `0`; profiler confirms prompt KV writer + varlen prefill attention launched | [`2026-05-15-hipengine-qwen35-varlen-full-attn-prefill-accepted.json`](results/2026-05-15-hipengine-qwen35-varlen-full-attn-prefill-accepted.json) | 2026-05-15 | Kernel correctness/profiler smoke only; no throughput claim. |
| Qwen3.5/PARO c=1 parent fixture equality | `hip_gfx1100` | `python3 scripts/qwen35_e2e_correctness.py --fixture fixtures/qwen35_paro/parent_512_32_seed1234.json --max-new-tokens 32 --max-layers 40 --json benchmarks/results/2026-05-15-hipengine-qwen35-c1-parent-fixture-accepted.json` | `passed=true`, `expected_match=true`, generated `[1739, 220, 16, 15, …]` | [`2026-05-15-hipengine-qwen35-c1-parent-fixture-accepted.json`](results/2026-05-15-hipengine-qwen35-c1-parent-fixture-accepted.json) | 2026-05-15 | Correctness fixture only; timings are diagnostic, no throughput claim. |
| Qwen3.5/PARO native compact prefill c=N generated equality | `hip_gfx1100` | `python3 scripts/qwen35_batch_packed_prefill_correctness.py --prompt-length 8 --max-layers 40 --batch-size {2,4,8} --compiler-version-file /tmp/hipengine-hipcc-version.txt --require-cached --json ...` | c=2/4/8 `finite_logits=true`, `generated_match=true`, `passed=true`; decode remains serial | [`c2`](results/2026-05-15-hipengine-qwen35-c2-native-compact-prefill-correctness-accepted.json), [`c4`](results/2026-05-15-hipengine-qwen35-c4-native-compact-prefill-correctness-accepted.json), [`c8`](results/2026-05-15-hipengine-qwen35-c8-native-compact-prefill-correctness-accepted.json) | 2026-05-15 | Correctness gate only; native compact prefill is wired, c-aware decode graph replay is still not a throughput path. |
| Qwen3.5/PARO c=N generated equality | `hip_gfx1100` | `python3 scripts/qwen35_batch_serial_correctness.py --scheduler ...` for c=2/4/8; exact commands in artifact | c=2/4/8 `finite_logits=true`, `generated_match=true`, `passed=true` | [`2026-05-15-hipengine-qwen35-cn-generated-equality-accepted.json`](results/2026-05-15-hipengine-qwen35-cn-generated-equality-accepted.json) | 2026-05-15 | Historical serial bridge correctness gate; superseded for prefill by native compact prefill equality above, decode remains serial. |
| `smoke_add` HIP runtime/build | `hip_gfx1100` | `python3 scripts/smoke.py --mode smoke-add-hip --n 1024` | `max_abs=0.0` | `~/.cache/hipengine/build/smoke-101db2a5ad5526c3/smoke_add.so` | 2026-05-13 | Correctness/build smoke only; no throughput claim. |

## Blocked / diagnostic benchmark attempts

These rows are **not** current-fastest hipEngine results. They are committed so
we do not lose exact commands, hardware/software context, correctness status,
and blocker evidence for attempted shapes. Their timing fields are diagnostic
only unless a future artifact has `status="accepted"` and `performance_claim=true`.

K1 dense INT8 KV status (2026-05-18): Qwen3.5-35B-A3B-PARO on W7900/gfx1100
landed a retained `int8_per_token_head` KV path with FP16 per-token/head scales
and no persistent BF16 KV shadow. The original 128K/128 comparison used the now-
removed temporary BF16 INT8-prefill oracle plus AOTriton attention, so it was a
storage/capacity diagnostic rather than a current speed claim: INT8 KV was
`-0.99%` prefill and `-3.20%` decode vs BF16 while reducing sampled VRAM by
`1.240 GiB` and retained KV by `49.6%`. The 256K/128 INT8 run passed both
sampled and tracked 24GiB-class targets after replacing the persistent full-
prompt prefill double buffer, releasing scratch around bulk prefill, reusing
AOTriton BF16 query scratch, and retaining a 3072-row full-attention query chunk:
sampled peak `24.330 -> 22.013 GiB`, tracked high-water `25.700 -> 23.766 GiB`.
#88 removes the transient BF16 oracle entirely for the 262K scratch gate, but its
direct streaming INT8 prefill kernel is a speed blocker at long context: the
2026-06-15 GPU1 single-run throughput diagnostic measured 128K/128 prefill
`1020.723 -> 23.425 tok/s` (`-97.7%`) vs the prior oracle/AOTriton INT8 row.
The follow-up is now a memory-safe fast INT8 prefill path, not more scratch
release work.

Shared-expert format finding (2026-05-17): shisa's unstripped checkpoint can run
with either packed PARO sidecars or the fp16 fallback shared expert. Packed is now
the default comparison A-side because it wins prefill and memory on every swept
shape, while legacy remains an explicit decode-only diagnostic B-side. After the
approved packed-path decode fusions (`paro_rotate2` gate/up plus fused
SiLU+down-rotate) and current long-context grouped-GQA defaults, packed vs legacy
prefill is `+10.9%/+9.0%/+7.9%/+4.6%` at 512/4K/32K/128K, while packed decode is
still `-3.1%/-3.0%/-2.0%/-1.9%`. Packed saves ~`0.052 GiB` tracked peak by
omitting legacy W8A16 shared-expert buffers. Remaining hypothesis: packed sidecar
decode still pays W4 unpack/dequant plus PARO rotation costs that legacy avoids
via load-time W8A16-prepared shared-expert matrices; further recovery likely needs
a deeper fused down-W4+combine path or precomputed rotation sin/cos, and still
requires a shisa correctness gate before promotion.

| Model | Quant | Workload | Path | Correctness / status | Diagnostic timing | Memory | Artifact | Last updated | Blocker / notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | gfx1151/Radeon 8060S c6 512/128 local generated-token equality, plus reduced 512/16 no-rowchunk rejects | Native compact batch decode with full-attention rowchunk2 only on layers `3,7,11,15,19,23,27,31`, native rows=6 linear attention, selected-c1 MoE with forced small-batch shared expert now routed through the MoE C dispatcher, native/batch projection, serial LM-head. | `status=diagnostic_retained`, `performance_claim=false`; generated-token equality passed for all six rows on the selected-rowchunk bridge. Reduced native no-rowchunk substage probes rejected full-attention O-projection-only repair at token 9 and dense-context batch-gate selected-layer repair at token 2. Retained-claim schema remains blocked by selected-c1 MoE/full-attention rowchunk fallback plus missing primitive/profiler/baseline gates. | c6 selected-rowchunk bridge `108.929 tok/s`, `54.716 ms` median step; C-dispatch cleanup `109.205 tok/s`, `54.610 ms`; previous all-full-layer rowchunk bridge `107.891 tok/s`, `55.293 ms`; old linear-rowchunk bridge `87.612 tok/s`, `68.282 ms`. No-rowchunk output-GEMV reject was `108.525 tok/s`, `52.264 ms` on reduced 512/16 but correctness-red. | not measured in compact summaries | [`selected rowchunks`](results/2026-07-09-hipengine-qwen35-c6-selected-full-rowchunks-summary.json), [`C-dispatch cleanup`](results/2026-07-09-hipengine-qwen35-c6-cdispatch-smallbatch-shared-summary.json), [`no-rowchunk rejects`](results/2026-07-09-hipengine-qwen35-c6-full-attn-no-rowchunk-substage-rejects-summary.json) | 2026-07-09 | Runtime retained defaults now select this selected-rowchunk c6 bridge when retained defaults are enabled. Next useful work is a full-attention substage hidden-bisect around native rows=6 context/scratch/state interaction, or a scheduler policy that avoids live c6 groups when faster c2/c4/c8 groups are available. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | GPU0 native sampler scalar-cache diagnostic: c1 repeated token `45` + warmup `4` / measured decode `64` | `HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=. python3 scripts/native_sampler_overhead_profile.py --json benchmarks/results/2026-06-16-native-sampler-scalar-cache.json`; same resident-session diagnostic after lazy caching for request-constant native sampler scalars and bias arrays. | `status=diagnostic_retained`, `performance_claim=true_for_copy_reduction`; GPU sampler suite passed `10/10`; script syntax and ruff checks passed; native route uses `sampler_mode=gpu_sample`; host route uses `sampler_mode=host_logits_sample`. | Greedy graph `116.369 tok/s`; greedy eager `111.348 tok/s`; native bounded top-k eager `94.596 tok/s`; host-logits top-k eager `32.180 tok/s`. Native is `0.813x` greedy graph, `0.850x` greedy eager, and `2.940x` host. Native measured decode H2D copies/token dropped `2 -> 0`; D2H stays `3` copies/token. Native `_sample_from_hidden_native` timing moved `4.550 -> 4.245 ms/token`; aggregate native tok/s is effectively neutral vs device-writeback (`94.842 -> 94.596`, `-0.3%`, run noise). | not measured in this diagnostic | [`2026-06-16-native-sampler-scalar-cache.json`](results/2026-06-16-native-sampler-scalar-cache.json) | 2026-06-16 | Retained because warmed sampled decode no longer performs per-token H2D scalar uploads. Next native overhead target is host result-readback coalescing or device-side continuation plumbing; sampler-kernel cost vs greedy argmax remains the broader gap. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | GPU0 native sampler device-writeback diagnostic: c1 repeated token `45` + warmup `4` / measured decode `64` | `HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=. python3 scripts/native_sampler_overhead_profile.py --json benchmarks/results/2026-06-16-native-sampler-device-writeback.json`; same resident-session diagnostic as the baseline row after sampler kernels gained optional direct writes to `lm_out_index` / `lm_out_value`. | `status=diagnostic_retained`, `performance_claim=true_for_copy_reduction`; GPU sampler suite passed `10/10`; script syntax and ruff checks passed; native route uses `sampler_mode=gpu_sample`; host route uses `sampler_mode=host_logits_sample`. | Greedy graph `116.509 tok/s`; greedy eager `111.996 tok/s`; native bounded top-k eager `94.842 tok/s`; host-logits top-k eager `33.600 tok/s`. Native is `0.814x` greedy graph, `0.847x` greedy eager, and `2.823x` host. Native measured decode H2D copies/token dropped `4 -> 2`; D2H stays `3` copies/token; the remaining H2D traffic is exactly `2` scalar uploads/token (`temperature`, `seed`). | not measured in this diagnostic | [`2026-06-16-native-sampler-device-writeback.json`](results/2026-06-16-native-sampler-device-writeback.json) | 2026-06-16 | Retained because it removes the legacy post-sample H2D token/logit writeback while preserving the existing `lm_out_index` / `lm_out_value` device contract. Next native overhead target is request-constant scalar-buffer caching; host result-readback coalescing is secondary. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | GPU0 native sampler overhead diagnostic: c1 repeated token `45` + warmup `4` / measured decode `64` | `HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=. python3 scripts/native_sampler_overhead_profile.py --json benchmarks/results/2026-06-16-native-sampler-overhead-profile.json`; one resident session, same repeated-token prompt for greedy graph, greedy eager, native bounded top-k eager, and host-logits top-k eager. | `status=diagnostic_retained`, `performance_claim=false`; all lanes generated 64 measured decode tokens; native route uses `sampler_mode=gpu_sample`; host route uses `sampler_mode=host_logits_sample`; script syntax and ruff checks passed. | Greedy graph `116.010 tok/s`; greedy eager `109.150 tok/s`; native bounded top-k eager `94.196 tok/s`; host-logits top-k eager `34.223 tok/s`. Native is `0.812x` greedy graph, `0.863x` greedy eager, and `2.752x` host. Native measured decode counts `4` H2D + `3` D2H Python-visible copies/token and `2` native scalar uploads/token (`temperature`, `seed`). | not measured in this diagnostic | [`2026-06-16-native-sampler-overhead-profile.json`](results/2026-06-16-native-sampler-overhead-profile.json) | 2026-06-16 | Graph replay explains only part of the native/greedy gap in this narrow control. Next higher-value overhead experiment is device-side selected-token/logit writeback; scalar-buffer caching is secondary. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | GPU0 native sampler scoped default promotion: c1 sampled prompt `45` / decode `64`, plus env-unset route smoke | `HIP_VISIBLE_DEVICES=0 HIPENGINE_HIP_ARCH=gfx1100 PYTHONPATH=.`, inline `LLM.generate_detailed` diagnostic with one resident LLM, `max_tokens=64`, one warmup plus three measured runs for `greedy_fast`, host-logits sampling (`temperature=0.7`, `top_k=4`; now reproduced with `HIPENGINE_QWEN35_NATIVE_SAMPLER=0`), and native GPU sampling. Default-route smoke ran with `env -u HIPENGINE_QWEN35_NATIVE_SAMPLER` and `max_tokens=16`. | `status=promoted_scoped_default`; `tests/test_gpu_sampler_kernel.py` passed `10/10`; PARO generator/sampler/capability regressions passed; host route reported `sampler_mode=host_logits_sample`, `full_vocab_logits_d2h=true`, `logits_d2h_bytes=993280`; native/default route reported `sampler_mode=gpu_sample`, `full_vocab_logits_d2h=false`, `logits_d2h_bytes=0`. | Median generated tok/s from the source benchmark: greedy `73.517`, host-logits sample `29.360`, native GPU sample `65.111`; native/host `2.218x`, native/greedy `0.886x`. | not measured in this smoke | [`default promotion`](results/2026-06-16-gpu0-native-sampler-default-promotion.json), [`source smoke`](results/2026-06-16-gpu0-native-sampler-promotion-smoke.json) | 2026-06-16 | Native sampling is default for supported PARO c=1 and scheduler-owned serial per-slot c>N sampled requests. True batched c>N, GGUF native sampling, `top_logprobs`, and unsupported processors/filter combinations remain host-fallback paths, not blockers for the scoped default. |
| Qwen3.6-35B-A3B PARO | w4_paro INT8 KV | GPU1 post-#88 direct streaming INT8 prefill diagnostic: `512/128`, `4K/128`, `128K/128` | `HIP_VISIBLE_DEVICES=1` TheRock ROCm 7.13, `scripts/qwen35_readme_sweep.py --engine paro --workloads 512/128 4K/128 128K/128 --warmup-runs 0 --measured-runs 1 --require-cached-build --kv-storage int8_per_token_head --kv-scale-dtype fp16 --kv-scale-granularity per_token_head`; one resident session allocated for max sequence `131205`; exact expanded flags in artifact. | `status=diagnostic_retained_blocked`, `performance_claim=false`; final token IDs stable `[9707]` for all three shapes and KV memory audit passed; no KL/top-1 gate; single measured run only. | Prefill tok/s `2045.109 / 772.551 / 23.425`; decode tok/s `120.075 / 117.868 / 68.118`. 128K prefill is `-97.7%` vs the prior RX 7900 XTX INT8 oracle/AOTriton row (`1020.723 -> 23.425 tok/s`), while decode is `+12.8%` (`60.404 -> 68.118 tok/s`). | tracked peak `19.790 / 20.759 / 20.910 GiB`; sampled HIP used peak `19.893 / 19.895 / 19.896 GiB`; no persistent BF16 KV shadow. | [`2026-06-15-gpu1-int8-prefill-streaming-throughput-diagnostic.json`](results/2026-06-15-gpu1-int8-prefill-streaming-throughput-diagnostic.json) | 2026-06-15 | Not promoted. #88 solved the 262K transient-oracle memory gate, but the direct streaming INT8 prefill kernel is not a throughput replacement for the old BF16-oracle/AOTriton INT8 prefill. Next step is a memory-safe fast INT8 prefill path. |
| Qwen3.6-35B-A3B README refresh | PARO w4 BF16 KV + GGUF Q4_K_S + llama.cpp Q4_K_M + vLLM GPTQ Int4 | W7900/GPU0 README comparison refresh: `512/128`, `1K/128`, `4K/128`, `32K/128`, `64K/128`, `128K/128`; concurrency `c=1,2,4,8` at 512/128 | [`scripts/run_w7900_readme_refresh.sh`](../scripts/run_w7900_readme_refresh.sh) from clean detached worktree commit `fbbc7bf8`; exact expanded commands are documented in this file's README sweep procedure. | `status=diagnostic_retained`, `performance_claim=false`; all JSON artifacts parsed; hipEngine measured rows used cached JIT builds with final IDs/finite logits recorded in raw artifacts; no new KL/top-1 gate, and cross-engine columns are cross-quant. | PARO prefill `2729.701/2906.950/2879.578/2079.424/1559.096/1053.919`, decode `115.227/102.927/105.253/91.965/77.666/60.349`; GGUF Q4_K_S prefill `2226.422/2528.347/2515.478/1871.997/1442.153/994.989`, decode `108.173/97.357/98.516/86.287/73.734/58.023`; concurrency aggregate hipEngine `115.36/115.35/160.74/190.15`, llama.cpp Vulkan `105.76/157.38/75.29/25.15`, vLLM OpenAI wall `20.04/38.42/73.28/116.56`. | PARO tracked peak `21.029/21.241/21.973/22.082/22.082/22.124 GiB`; GGUF tracked peak `25.108 GiB`; llama.cpp HIP sampled peak `21.128/21.139/21.196/21.738/22.416/23.609 GiB`; llama.cpp Vulkan sampled peak `20.768/20.727/20.786/21.363/22.019/23.332 GiB`. | [`summary`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-summary.json), [`PARO`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-hipengine-paro-packed-5run.json), [`GGUF`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-hipengine-gguf-q4ks-5run.json), [`llama.cpp HIP`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-llamacpp-hip-q4km-f16kv.json), [`llama.cpp Vulkan`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-llamacpp-vulkan-q4km-f16kv.json), [`hipEngine concurrency`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-hipengine-concurrency-w7900/summary.json), [`llama.cpp concurrency`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-llamacpp-vulkan-concurrency-w7900/summary.json), [`vLLM`](results/2026-06-14-w7900-gpu0-readme-refresh-20260614-141414-vllm-localbuild-gptq-int4-concurrency-c1-c8-w7900.json) | 2026-06-14 | Historical 2026-06-14 refresh retained for audit; active GGUF comparison rows are now Q4_K_M and were refreshed on 2026-06-17. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | native c=8 retained profiler preflight: 512/128 on RX 7900 XTX / `HIP_VISIBLE_DEVICES=1` | `scripts/qwen35_batch_c_sweep.py --batch-sizes 1,8` with repo-scoped compiler-version/c1/serial/primitive artifacts, batched-LM-head sampler evidence, and compact `rocprofv3 --kernel-trace` summary. | `status=blocked`, `performance_claim=false`; primitive c=8, c=1 native scaling baseline, c=8 serial-bridge scaling baseline, profiler-summary precondition, retained profiler-synthesis postcondition, and c=8 generated-token equality all passed (`prefixes=[137,137,137,137,137,137,137,137]`). | c=1 native decode `133.529 tok/s`; c=8 serial bridge decode `103.666 tok/s` aggregate / `12.958 tok/s` per request; c=8 native diagnostic decode `108.125 tok/s` aggregate / `13.516 tok/s` per request. Profiler compact trace totals `3.025s` native-batch kernel time including `batch_argmax_stage{1,2}` sampler kernels (`10.717 ms`). | c=1 native tracked peak `18.078 GiB`; c=8 native diagnostic allocator peak `20.499 GiB`. | [`summary`](results/2026-06-02-hipengine-qwen35-native-c8-profiler-preflight/summary.json), [`profiler`](results/2026-06-02-hipengine-qwen35-native-c8-profiler-preflight/profiler-c8.json), [`no-flag sampler matrix`](results/2026-06-02-hipengine-qwen35-native-default-sampler-equality-matrix/summary.json), [`output-labeled matrix`](results/2026-06-02-hipengine-qwen35-native-default-output-labeled-equality-matrix/summary.json), [`repeat2 matrix`](results/2026-06-02-hipengine-qwen35-native-repeat2-equality-matrix/summary.json), [`c2 variability fingerprint`](results/2026-06-02-hipengine-qwen35-native-c2-primary-variability/summary.json), [`auto-QKV/Z matrix`](results/2026-06-02-hipengine-qwen35-native-auto-qkvz-equality-matrix/summary.json), [`full-attn batch-GEMV output matrix`](results/2026-06-02-hipengine-qwen35-native-fullattn-batchgemv-output-matrix/summary.json), [`linear batch-GEMV output matrix`](results/2026-06-02-hipengine-qwen35-native-linear-batchgemv-output-matrix/summary.json), [`batched selected-c1 MoE matrix`](results/2026-06-02-hipengine-qwen35-native-batched-selected-moe-matrix/summary.json), [`promoted selected-c1 MoE matrix`](results/2026-06-02-hipengine-qwen35-native-selected-moe-promoted-matrix/summary.json), [`grouped MoE red probe`](results/2026-06-02-hipengine-qwen35-native-grouped-moe-red-probe/summary.json), [`hidden MoE parity probe`](results/2026-06-02-hipengine-qwen35-native-hidden-moe-parity-probe/summary.json), [`promoted selected-QKV/Z matrix`](results/2026-06-02-hipengine-qwen35-native-selected-qkvz-promoted-matrix/summary.json), [`promoted equality gate matrix`](results/2026-06-02-hipengine-qwen35-native-equality-gate-promoted-matrix/summary.json), [`promoted context gate matrix`](results/2026-06-02-hipengine-qwen35-native-context-gate-promoted-matrix/summary.json), [`explicit batched sampler control`](results/2026-06-02-hipengine-qwen35-native-explicit-batched-sampler-control-matrix/summary.json), [`serial sampler control`](results/2026-06-02-hipengine-qwen35-native-serial-sampler-control-matrix/summary.json) | 2026-06-02 | Completes c=2/c=4/c=8 profiler/scaling preflight coverage with sampler profiler provenance green; no-flag retained-bench equality matrix now also passes c=2/c=4/c=8 with row-aware sampler metadata, the output-labeled rerun records linear output as `batch_gemv`, the two-repeat matrix passed all six runs, the auto projection default now uses selected-QKV/Z with native A/B for c=8, row-aware batch-GEMV linear and full-attention outputs no longer contribute diagnostic blockers, batched selected-c1 MoE removes the per-row MoE blockers, promoted selected-c1 MoE metadata removes the selected-c1 MoE decode blocker while preserving the grouped-compact retained target, the grouped-MoE red probe shows row 0 stops at prefix 82 when grouped MoE is enabled in linear layers, full-attention layers, or both, the hidden MoE parity probe shows the default selected/per-row MoE path is hidden-green vs an independent c=1 native-batch oracle while each grouped variant is hidden-red, promoted selected-QKV/Z metadata removes the generic QKV/Z projection decode blocker while preserving native projection-dispatch gating, promoted equality-gate metadata removes the stale generated-equality blocker only inside artifacts whose generated-token equality passed, promoted context-gate metadata removes the stale BF16/context<1024 full-attention support caveat only inside artifacts with native full-attention context evidence, and explicit `batched_lm_head` plus `serial_lm_head` controls pass c=2/c=4/c=8. Retained promotion remains blocked by non-full-native projection/MoE and missing graph-replay profiler evidence; the c=2 variability fingerprint preserves one transient prefix-82/prefix-104 batched-sampler sample before reruns at 137, so no c>N throughput/scaling or deterministic-stability claim is made. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | native c=4 retained profiler preflight: 512/128 on RX 7900 XTX / `HIP_VISIBLE_DEVICES=1` | `scripts/qwen35_batch_c_sweep.py --batch-sizes 1,4` with repo-scoped compiler-version/c1/serial/primitive artifacts, batched-LM-head sampler evidence, and compact `rocprofv3 --kernel-trace` summary. | `status=blocked`, `performance_claim=false`; primitive c=4, c=1 native scaling baseline, c=4 serial-bridge scaling baseline, profiler-summary precondition, retained profiler-synthesis postcondition, and c=4 generated-token equality all passed (`prefixes=[137,137,137,137]`). | c=1 native decode `133.146 tok/s`; c=4 serial bridge decode `110.347 tok/s` aggregate / `27.587 tok/s` per request; c=4 native diagnostic decode `99.890 tok/s` aggregate / `24.972 tok/s` per request. Profiler compact trace totals `1.652s` native-batch kernel time including `batch_argmax_stage{1,2}` sampler kernels (`5.856 ms`). | c=1 native tracked peak `18.078 GiB`; c=4 native diagnostic allocator peak `19.143 GiB`. | [`summary`](results/2026-06-02-hipengine-qwen35-native-c4-profiler-preflight/summary.json), [`profiler`](results/2026-06-02-hipengine-qwen35-native-c4-profiler-preflight/profiler-c4.json) | 2026-06-02 | Extends profiler/scaling preflight from c=2 to c=4 with sampler profiler provenance green; retained promotion remains blocked by non-full-native decode/projection/MoE and missing graph-replay profiler evidence, so no c>N throughput/scaling claim is made. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | native c=2 retained profiler preflight: 512/128 on RX 7900 XTX / `HIP_VISIBLE_DEVICES=1` | `scripts/qwen35_batch_c_sweep.py --batch-sizes 2` with repo-scoped compiler-version/c1/serial/primitive artifacts, batched-LM-head sampler evidence, and compact `rocprofv3 --kernel-trace` summary. | `status=blocked`, `performance_claim=false`; primitive c=2, c=1 native scaling baseline, c=2 serial-bridge scaling baseline, profiler-summary precondition, retained profiler-synthesis postcondition, and c=2 generated-token equality all passed (`prefixes=[137,137]`). | c=1 native decode `134.112 tok/s`; c=2 serial bridge decode `79.851 tok/s` aggregate / `39.925 tok/s` per request; c=2 native diagnostic decode `62.941 tok/s` aggregate / `31.470 tok/s` per request. Profiler compact trace totals `0.994s` native-batch kernel time including `batch_argmax_stage{1,2}` sampler kernels (`3.337 ms`). | c=1 native tracked peak `18.078 GiB`; c=2 native diagnostic allocator peak `18.466 GiB`. | [`summary`](results/2026-06-02-hipengine-qwen35-native-c2-profiler-preflight/summary.json), [`profiler`](results/2026-06-02-hipengine-qwen35-native-c2-profiler-preflight/profiler-c2.json) | 2026-06-02 | Profiler evidence is now present and sampler profiler provenance is green; retained promotion remains blocked by non-full-native decode/projection/MoE and missing graph-replay profiler evidence, so no c>N throughput/scaling claim is made. |
| Qwen3.6-35B-A3B PARO | w4_paro BF16 KV | W7900 TheRock 7.13 README persistent 5-run refresh: 512/128, 4K/128, 32K/128, 128K/128 | `scripts/qwen35_readme_sweep.py`; one resident PARO session allocated for max requested context, 2 warmups + 5 measured runs per shape, graph replay decode; measured code commit `c5c8bab1`, clean TheRock ROCm 7.13 (`HIP version: 7.13.26162-1140233ffe`). | `status=diagnostic_retained`, `performance_claim=false`; final token IDs stable `[9707,9707,9707,9707,9707]` and finite final logits in measured runs, KV memory audit passed, but no new KL/top-1 gate for shisa/PARO production rows. | Median prefill tok/s `2708.314 / 2871.122 / 2075.471 / 1054.427`; median decode tok/s `114.724 / 105.468 / 91.922 / 60.216`. | Max-context persistent-session tracked peak `23.098 / 25.113 / 25.222 / 25.222 GiB`; TheRock `hipMemGetInfo` reports invalid/low totals in the mixed userspace setup, so tracked allocator memory is retained. | [`2026-06-14-w7900-therock713-hipengine-paro-packed-readme-persistent-5run-diagnostic.json`](results/2026-06-14-w7900-therock713-hipengine-paro-packed-readme-persistent-5run-diagnostic.json) | 2026-06-14 | Current PARO topline refresh. The matching system `/opt/rocm` 7.2 row remains diagnostic only; short-shape hipEngine peak is not a minimum-fit number because the session is allocated for the whole 128K sweep. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_s | W7900 TheRock 7.13 README persistent 5-run refresh: 512/128, 4K/128, 32K/128, 128K/128 | `HIPENGINE_GGUF_DECODE_REPACK=1 scripts/qwen35_readme_sweep.py`; one resident GGUF session allocated for max requested context, 2 warmups + 5 measured runs per shape, bulk prefill + GEMV graph decode; measured code commit `c5c8bab1`, clean TheRock ROCm 7.13. | `status=diagnostic_retained`, `performance_claim=false`; latest MTP-bearing local GGUF declares 41 blocks but maps 40 AR layers and ignores 20 trailing `blk.40.nextn.*` tensors; finite final logits; stable final IDs `[220]`, `[570]`, `[234921]`, `[1510]` across the four shapes; effective WMMA prefill and GEMV decode true. | Median prefill tok/s `2262.097 / 2544.475 / 1878.052 / 995.295`; median decode tok/s `109.347 / 99.873 / 86.486 / 58.066`. | Max-context persistent-session tracked peak `25.108 / 25.108 / 25.108 / 25.108 GiB`; TheRock `hipMemGetInfo` reports invalid/low totals in the mixed userspace setup, so tracked allocator memory is retained. | [`2026-06-14-w7900-therock713-hipengine-gguf-q4ks-readme-persistent-5run-diagnostic.json`](results/2026-06-14-w7900-therock713-hipengine-gguf-q4ks-readme-persistent-5run-diagnostic.json) | 2026-06-14 | Historical GGUF Q4_K_S topline refresh. The preceding system `/opt/rocm` 7.2 attempt reproduced the known W7900 GGUF prefill slowdown and was not promoted; this row is retained for audit only and is superseded as the active W7900 GGUF comparison by the 2026-06-17 Q4_K_M rows. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #32 P9.G1 final acceptance: 512/0 + 512/128 | Requested P8 WMMA prefill + P9 GEMV decode with resident decode-repack (`--use-wmma-prefill --use-gemv-decode`, `HIPENGINE_GGUF_DECODE_REPACK=1`). qwen35moe safety keeps `effective_wmma_prefill=false` and `effective_gemv_decode=true`. | `status=blocked_prefill_target_not_met`, `performance_claim=false`; P9.E2 accepted (`KL 0`, top-1 `100%`, deterministic tails); targeted dispatch/ops tests passed (`42 passed`). | 512/0 rocprof total prefill kernel time `1004.494 ms` vs acceptance `<=350 ms` (stretch `<=250 ms`); wall prefill median `505.132 tok/s`. 512/128 graph decode meets the decode floor: `98.144 tok/s` median vs `>=95`, but misses stretch `>=110`. | tracked peak `21.343 GiB`; HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_g1-final-acceptance-blocked.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_g1-final-acceptance-blocked.json) | 2026-05-20 | Final P9 combined acceptance remains blocked by prefill: requested WMMA prefill is safety-disabled after P9.E2's unsafe-path rejection, so the 512/0 path stays far above target. Decode acceptance is covered by the P9.D18/P9.B7 row above. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #48 P9.C17 final #27 gate / no-wire decision | No runtime Q4 redesign wired: P9.C15 rejected Q4T16 compact32, and P9.C16 rejected compact tile-list/no-padding plus wider-column proxies. | `status=blocked_no_q4_redesign_to_wire`, `performance_claim=false`; carry forward P9.C11 correctness passing bundle (`143` tests, finite deterministic 512/128 final token `220`). | Final #27 combined bucket remains `140.110 ms` vs `<=110 ms` target (`gap 30.110 ms`): Q4 `58.126`, Q5 `27.043`, Q6 `2.656`, Q8 `52.285`. Candidate evidence: Q4T16 best `59.395 ms`, no-padding lower bound `54.775 ms`, `64x16=61.868 ms`, `64x32=91.831 ms`. | tracked peak carried forward `20.886 GiB`; HIP sampled `21.354 GiB`; no new memory path. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c17-no-q4-redesign-blocked.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c17-no-q4-redesign-blocked.json) | 2026-05-20 | #27 must remain open/blocked. Further Q4 selected-MoE work should move to parent kernel R&D/new design before any hipENGINE runtime wiring; decode target is covered by the accepted P9.D18 row above. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #47 P9.C16 selected-MoE alternative evaluation: 512/0 replay/model | Evaluated alternatives after P9.C15: compact tile-list/no-padding ABI model from real routing counts, plus measured wider-column raw selected WMMA tile proxies (`64x16`, `64x32`). | `status=rejected_no_inrepo_alternative_selected`, `performance_claim=false`; no broad runtime change selected. | Raw Q4 selected gate+up `62.199 ms`; optimistic no-padding lower bound `54.775 ms`; measured `64x16` Q4 `61.868 ms`, `64x32` Q4 `91.831 ms`. Padding is only `13.45%` and residual tails `5.40%`, so metadata/tail compaction cannot hit `<=35-40 ms`. | no new memory path; modeled only. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c16-selected-moe-alternatives.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c16-selected-moe-alternatives.json) | 2026-05-20 | No winning Q4 redesign for #48. Further Q4 selected-MoE work should move to parent kernel R&D/new design; hipENGINE can refocus on #51/#28 blockers. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #46 P9.C15 Q4T16 selected-dual WMMA replay sweep: 512/0 | Replayed qwen35moe real 512-token compact-MoE routing with the P9.C14 Q4T16 compact32 selected-dual WMMA consumer for all layers and launch-bound min-blocks `{1,2,4}`. | `status=rejected_target_not_met`, `performance_claim=false`; P9.C14 synthetic BF16/FP16 correctness bundle passes (`28 passed`), but full replay misses the continuation target. | Raw Q4 selected gate+up `62.199 ms`; best Q4T16 (min-blocks `1`) `59.395 ms` (`-4.5%`), all-layer min-blocks `2` `59.680 ms`, min-blocks `4` `59.689 ms`; selected-MoE total `93.138 -> 92.478 ms` (`-0.7%`) vs target Q4 `<=35-40 ms`. | all-layer Q4T16 replacement would be `11.5625 GiB` for gate+up tensors (replacement-style, not sidecar); replay materialized/freed per layer. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c15-q4t16-replay-rejected.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_c15-q4t16-replay-rejected.json) | 2026-05-20 | Rejected as too small to unblock #27. Continue with P9.C16 alternative selected-MoE design rather than wiring this compact32 Q4T16 path into default runtime. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #51 P9.D15 full-attention BF16-key RoPE decode: 512/128 | GGUF decode-repack + GEMV graph replay with a GGUF F32-weight Qwen head-RMSNorm+RoPE variant that consumes the full-attention K projection as BF16 input, removing the separate `bf16_to_f32` conversion launch. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; 16-token override also accepted; GGUF ops/dispatch tests passed (`40 passed`). | D14 baseline -> D15: median decode `90.149 -> 90.868 tok/s` (`+0.80%`); target remains `>=95`; prefill median `505.598 -> 506.218 tok/s` (`+0.12%`, noise). 512/16 rocprof diagnostic: total dispatches `10138 -> 9968`; removed `bf16_to_f32` decode work (`0.302 ms / 159` dispatches); total decode kernel time `150.736 -> 150.129 ms`. | tracked peak remains `21.343 GiB`; HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d17-key-bf16-rope.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d17-key-bf16-rope.json) | 2026-05-20 | Retained as a correctness-neutral launch removal at the time; superseded by the accepted P9.D18 split-K grouped-GQA decode row above, which reaches `>=95 tok/s`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #51 P9.D14 Q8T16 F32-input `ssm_out` decode: 512/128 | GGUF decode-repack + GEMV graph replay with qwen35moe rows=1 `ssm_out` routed through a Q8_0 T16 F32-input/BF16-output single GEMV variant directly from the FP32 GDN output, removing the preceding `f32_to_bf16` conversion launch. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; Q8T16 CPU-oracle/dispatch tests passed (`60 passed`). | D13 baseline -> D14: median decode `89.303 -> 90.149 tok/s` (`+0.95%`); target remains `>=95`; prefill median `505.539 -> 505.598 tok/s` (`+0.01%`, noise). 512/16 rocprof diagnostic: total dispatches `10648 -> 10138`; removed `f32_to_bf16` decode work (`0.860 ms / 478` dispatches); total decode kernel time `152.461 -> 150.736 ms`. | tracked peak remains `21.343 GiB`; HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d16-q8t16-f32-ssm-out.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d16-q8t16-f32-ssm-out.json) | 2026-05-20 | Retained as a correctness-neutral launch removal; #51/#52/#26 still need a deeper selected-MoE/T16 or lm-head/attention decode reduction to hit `>=95 tok/s`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #51 P9.D13 dense BF16 alpha/beta dual decode: 512/128 | GGUF decode-repack + GEMV graph replay with qwen35moe rows=1 linear-attention `ssm_alpha+ssm_beta` projections routed through one existing `dense_dual_gemv_out_bf16` launch into a tiny combined scratch buffer. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; targeted dispatch/dense tests passed (`40 passed`). | D10 baseline -> D13: median decode `88.801 -> 89.303 tok/s` (`+0.56%`); target remains `>=95`; prefill median `504.937 -> 505.539 tok/s` (`+0.12%`, noise). 512/16 rocprof diagnostic: dense alpha/beta work `2.950 ms / 960` singleton dispatches -> `1.667 ms / 478` dual dispatches; total decode kernel time `156.247 -> 152.461 ms`. | tracked peak `21.343 GiB` (+128 bytes); HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d15-dense-dual-alpha-beta.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d15-dense-dual-alpha-beta.json) | 2026-05-20 | Retained as a correctness-neutral launch reduction; #51/#52/#26 still need a deeper selected-MoE/T16 or lm-head/attention decode reduction to hit `>=95 tok/s`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #28 P9.D10 Q8T16 dual-split 64-thread launch: 512/128 | GGUF decode-repack + GEMV graph replay with separate-output Q8T16 dual-split decode pairs launched at 64 threads/block instead of 128; ABI and dispatch policy unchanged. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; Q8T16 CPU-oracle/dispatch tests passed. | D9 baseline -> D10: median decode `88.243 -> 88.801 tok/s` (`+0.63%`); target remains `>=95`; prefill median `499.356 -> 504.937 tok/s` (`+1.12%`, noise). 512/16 rocprof diagnostic: dual-split Q8T16 bucket `20.685 -> 19.460 ms` across 480 dispatches. | tracked peak unchanged at `21.343 GiB`; HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d10-q8t16-dual-split-64.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d10-q8t16-dual-split-64.json) | 2026-05-20 | Retained as a tiny correctness-neutral launch-width win; #51/#52/#26 still need a deeper selected-MoE/T16 decode reduction to hit `>=95 tok/s`. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #28 P9.D9 Q8T16 full-attention Q/K/V triple dispatch: 512/128 | GGUF decode-repack + GEMV graph replay with same-input Q8T16 `attn_q+attn_k+attn_v` projections routed through a new split-output triple GEMV while preserving Q/K/V scratch buffers. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; Q8T16 CPU-oracle, dispatch tests, and rocprof smoke passed. | D7 baseline -> D9: median decode `87.961 -> 88.243 tok/s` (`+0.32%`); target remains `>=95`; prefill median `500.480 -> 499.356 tok/s` (`-0.22%`, noise). | tracked peak unchanged at `21.343 GiB`; HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d9-q8t16-triple-qkv.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d9-q8t16-triple-qkv.json) | 2026-05-20 | Retained as a correctness-neutral full-attention launch reduction, but still too small to unblock #51/#52/#26 alone; remaining gap is selected-MoE/T16 decode dominated. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #28 P9.D7 Q8T16 qkv+gate pair dispatch: 512/128 | GGUF decode-repack + GEMV graph replay with unequal-width same-input Q8T16 `attn_qkv+attn_gate` projections routed through the D6 split-output dual GEMV while preserving `linear_qkv`/`linear_z` scratch buffers. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; dispatch tests passed. | D6 baseline -> D7: median decode `86.502 -> 87.961 tok/s` (`+1.69%`); target remains `>=95`; prefill median `501.384 -> 500.480 tok/s` (`-0.18%`, noise). | tracked peak unchanged at `21.343 GiB`; HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d7-q8t16-qkv-gate-pair.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d7-q8t16-qkv-gate-pair.json) | 2026-05-20 | Largest retained #28 launch-dispatch win so far, but still too small to unblock #51/#52/#26 alone; remaining gap needs deeper Q8/full-attention decode reductions. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #28 P9.D6 Q8T16 split-output pair dispatch: 512/128 | GGUF decode-repack + GEMV graph replay with same-input Q8T16 projection pairs (`attn_k+attn_v`, `ssm_alpha+ssm_beta`) routed through a new split-output dual GEMV while preserving separate scratch buffers. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; unit CPU-oracle and rocprof smoke passed. | D4 baseline -> D6: median decode `86.025 -> 86.502 tok/s` (`+0.55%`); target remains `>=95`; prefill median `501.107 -> 501.384 tok/s` (`+0.06%`). | tracked peak unchanged at `21.343 GiB`; HIP sampled peak median `21.807 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d6-q8t16-pair-dispatch.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d6-q8t16-pair-dispatch.json) | 2026-05-20 | Retained because it removes Q8T16 launches for K/V and alpha/beta pairs, but it is still too small to unblock #51/#52/#26 alone; remaining gap needs deeper Q8/full-attention decode reductions. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #28 P9.D4 Q4T16 decode-only SiLU fusion: 512/128 | GGUF decode-repack + GEMV graph replay with rows=1 Q4T16 selected gate/up GEMV fused with split-kernel-equivalent BF16 SiLU*up; rows>1 bulk prefill remains split pair+SiLU. | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 accepted with KL `0`, top-1 `100%`, deterministic tails; unit bit-equality and rocprof smoke passed. | D1 baseline -> D4: median decode `85.817 -> 86.025 tok/s` (`+0.24%`); target remains `>=95`; prefill median `502.138 -> 501.107 tok/s` (`-0.21%`, split prefill path retained). | tracked peak unchanged at `21.343 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d4-q4t16-silu-decode.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d4-q4t16-silu-decode.json) | 2026-05-20 | Retained because it removes one selected-expert SiLU launch per MoE layer/token in decode, but it is too small to unblock #51/#52/#26 alone; continue with D3/D5 or deeper Q8/full-attention reductions. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #28 P9.D1 split router cooperative decode: 512/128 | GGUF decode-repack + GEMV graph replay with qwen35moe c=1 router expert logits, shared-gate logit, and top-k selection fused into `qwen35_router_topk_split_shared_coop_out_kernel` (separate expert/shared BF16 weight pointers, no resident concatenation). | `status=accepted_small_op_optimization_target_still_blocked`, `performance_claim=true`; P9.E2 gate accepted with KL `0`, top-1 `100%`, deterministic tails; unit CPU-router fixture and rocprof smoke passed. | 512/128 graph replay median decode `85.728 -> 85.817 tok/s` (`+0.10%`), prefill `501.262 -> 502.138 tok/s`; target remains `>=95 tok/s`. | tracked peak unchanged at `21.343 GiB`. | [`2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d1-router-split-coop.json`](results/2026-05-20-hipengine-qwen36-35b-a3b-q4km-p9_d1-router-split-coop.json) | 2026-05-20 | Retained because it removes two decode router launches per MoE layer/token and is correctness-neutral, but it is too small to unblock #51/#52/#26 alone; continue with D2/D3 or deeper Q8/full-attention reductions. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #26 P9.B7 decode GEMV retention: 512/128 | Graph replay decode with `--use-wmma-prefill` and the P9 rows=1 GEMV decode opt-in (`--use-gemv-decode`) after fixing graph capture to honor the session GEMV toggle and stream-capturable MoE scratch zeroing. | `status=rejected_correctness_and_perf`, `performance_claim=false`; pre-#49 unsafe P9.E2 rejected the real WMMA+GEMV opt-in combo (`KL 5.993`, top-1 `5.43%`) despite finite logits and deterministic tail. #49 now safety-disables those opt-ins, so this row remains blocked on repacked fast paths rather than correctness fallback. | 512/128 graph medians: prefill `1668.908 tok/s`, decode `63.033 tok/s` vs task #16/current `62.557` (`+0.8%`) and target `>=95`. 512/16-minus-512/0 rocprof decode deltas show selected pack8 GEMV kernels active (`85.235 ms` graph / `123.490 ms` eager) but legacy `prefill_out` remains a large bucket (`72.960 ms` graph / `94.725 ms` eager), so decode needs repacked/layout kernels rather than another launch-only tweak. | tracked peak `20.886 GiB`; HIP sampled peak `21.348 GiB` in the raw bench JSON. | [`2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_b7-decode-gemv-rejected.json`](results/2026-05-19-hipengine-qwen36-35b-a3b-q4km-p9_b7-decode-gemv-rejected.json) | 2026-05-19 | Blocked by (1) P9.E2 correctness drift, and (2) remaining raw-GGUF/`prefill_out` decode work. Reprioritized follow-up is a correctness fix plus resident GGUF decode repack/layout for Q4_K selected gate/up, Q5/Q6 selected down, and Q8_0 dense/shared paths. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #19 P9.A3 GDN k2/segments_k2 chain acceptance: 512/0 + 512/128 | Opt-in fast-bulk prefill keeps the P8.6 compact grouped scheduler + selected raw-Q4_K/Q5_K/Q6_K WMMA from task #16 and routes the qwen35moe GDN through the P9.A1 chain: `qwen35_linear_attn_prefill_prepare_f32_bf16` -> `qwen35_gdn_prefill_recurrent_segments_k2_f32` -> `qwen35_gdn_prefill_rmsnorm_gate_bf16`, all resolved via the registry-only dispatch added in P9.A1. Fused `decode_order_bf16` is fully gone from the qwen35moe prefill path. No sidecar/repack; raw GGUF expert bytes stay resident. | `status=accepted`, `performance_claim=true`; P9.A2 CPU-reference GDN fixture (18 tests) and P9.A1 routing tests pass; E2E parity on the GDN-isolated path (native_attention_bulk_ffn) is **bit-exact** with the row-GEMV serial reference (KL `0.0`, top-1 match token `4469`). 512/128 graph runs are finite + deterministic across 3 measured runs (final token `220`). Cumulative compact-MoE WMMA path keeps the P8 carryover KL `0.707` (down from KL `3.892` at task #16), tracked under tasks #28/#30 -- the GDN chain itself contributes zero KL drift. rocprof confirms only `qwen35_gdn_prefill_recurrent_segments_k2_kernel`, `qwen35_linear_attn_prefill_prepare_kernel`, and `qwen35_gdn_prefill_rmsnorm_gate_bf16_kernel` on the linear-attention prefill path. | GDN prefill bucket `666.877 ms / 30 disp` -> `56.274 ms / 90 disp` across the chain (`~11.85x` reduction; well under the `<=200 ms` P9.A3 acceptance target). Total prefill kernel time `907.813 ms -> 296.756 ms` (`~3.06x`, `0.580 ms/prefill token`). 512/0 wall prefill `534.406 -> 1508.696 tok/s` (`+182.30%`). 512/128 graph medians: prefill/decode `529.598/62.584 -> 1505.969/62.688 tok/s` (decode unchanged; rewire is task #26 P9.B7). One remaining `gguf_k_pack8_prefill_out_kernel<unsigned short,float,6>` in 512/0 prefill is the Q6_K lm-head logits projection (~`1.06 ms`), not the MoE prefill path. | tracked peak `20.886 GiB`; HIP phase-sampled peak `21.342 GiB` (512/0) and `21.352 GiB` (512/128) on the available RX 7900 XTX/gfx1100. | [`2026-05-18-hipengine-qwen36-35b-a3b-q4km-p9_a3-gdn-k2-chain-accepted.json`](results/2026-05-18-hipengine-qwen36-35b-a3b-q4km-p9_a3-gdn-k2-chain-accepted.json) | 2026-05-18 | Acceptance target met on local gfx1100; W7900 rerun remains unverified. Decode wall-clock and rocprof bucket totals reflect the legacy `*_prefill_out_*` family (default-off P9.B6 dispatch); task #26 P9.B7 measures the opt-in route. 512/128 graph rocprof times out after 1800 s (same pathology as task #16), so the retained full-run trace is eager-decode for symbol visibility; graph wall-clock numbers above are from the 3-run wall bench, not rocprof. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #27 P9.C hot-expert selected-MoE final: 512/0 + 512/128 | P9.C retained defaults after rejected/blocked hot variants: Q4_K selected dual `32x16`, Q5_K/Q6_K selected down legacy `16x16`, selected launch-bound min-blocks `2`, Q8_0 shared gate+up dual concat WMMA `16x32`, Q8_0 shape-aware singles (`2048x8192`/`2048x4096` -> `16x32`, `4096x2048` -> `64x32`, `2048x512` -> `16x32`). Rejected/not retained: Q4 hot/full-tile, Q4 scale/min sidecar, Q5 decode-hoist, Q6 larger tiles, tail/no-padding hybrid. | `status=blocked_target_not_met`, `performance_claim=false`; final adjacent correctness bundle passes (`143` tests across Q8_0 dual/single, Q4_K selected, Q5_K/Q6_K selected, dispatch/routing, replay helpers); 512/128 graph bench final logits finite with deterministic final token `220`. | Current 512/0 combined target bucket Q8_0 WMMA + Q4_K selected dual + Q5/Q6 selected down: `140.110 ms` vs target `<=110 ms` (gap `30.110 ms`); previous P9.C1 blocked artifact was `139.442 ms`, so this is neutral/noise after rejected prototypes. Current 512/0 wall median prefill `1661.788 tok/s`; 512/128 medians prefill/decode `1677.561/62.557 tok/s`. rocprof buckets: Q8_0 `52.285 ms / 210`, Q4_K `58.126 ms / 40`, Q5_K `27.043 ms / 37`, Q6_K `2.656 ms / 3`. | tracked peak `20.886 GiB`; HIP sampled peak `21.348 GiB` (512/0) and `21.354 GiB` (512/128) on the available RX 7900 XTX/gfx1100. | [`2026-05-18-hipengine-qwen36-35b-a3b-q4km-p9_c11-hot-expert-final-blocked.json`](results/2026-05-18-hipengine-qwen36-35b-a3b-q4km-p9_c11-hot-expert-final-blocked.json) | 2026-05-18 | Blocked: #27 cannot close because target is missed. Next single bottleneck is Q4 selected dual (`58.1 ms`), but shallow hot/tail/scale-sidecar variants regressed; likely next direction is a deeper expert-weight repack/layout or different selected-MoE kernel design that avoids raw GGUF-K repeated decode without a large side stream. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #16 P8 compact-MoE WMMA acceptance: 512/0 + 512/128 (superseded by task #19) | Opt-in fast-bulk prefill uses the P8.6 compact grouped scheduler (`group_count/prefix/scatter_gather/wmma_tile_map`) plus selected raw-Q4_K dual gate+up WMMA, BF16 SiLU over concatenated gate/up, selected raw-Q5_K/Q6_K down WMMA, weighted lane scatter, and shared-gate residual combine. No sidecar/repack; raw GGUF expert bytes stay resident. | `status=accepted`, `performance_claim=true`; selected compact Q4_K/Q5_K/Q6_K CPU-reference fixtures and routing/dispatch tests pass (`68 passed`). 512/128 graph runs have finite deterministic final token `796`. Optional serial-vs-WMMA bulk parity probe drifts (`KL=3.89`, top-1 mismatch) because WMMA opt-in changes reduction order/half operands; retained as a diagnostic, not the P8 kernel correctness gate. rocprof confirms `gguf_q4_k_selected_dual_wmma_prefill_compact_kernel<unsigned short>` and `gguf_k_selected_wmma_prefill_compact_kernel<unsigned short,5/6>` launch. | 512/0 3-run median wall prefill `534.406 tok/s` (`0.958 s`). Clean 512/0 rocprof total prefill kernel time `907.813 ms`, meeting the P8 acceptance target `<=1500 ms` but not stretch `<=700 ms`; remaining top bucket is GDN recurrent `666.877 ms`. 512/128 graph medians: prefill/decode `529.598/62.584 tok/s`. vs P8.1 512/0 Q8-only WMMA: total kernel `2953.6 -> 907.8 ms` (`-69.3%`), prefill `172.822 -> 534.406 tok/s` (`+209.2%`). | tracked peak `20.886 GiB`; HIP phase-sampled peak `21.348 GiB` for 512/0 and `21.354 GiB` for 512/128 on the available RX 7900 XTX/gfx1100. | [`2026-05-18-hipengine-qwen36-35b-a3b-q4km-p8-compact-moe-wmma-accepted.json`](results/2026-05-18-hipengine-qwen36-35b-a3b-q4km-p8-compact-moe-wmma-accepted.json) | 2026-05-18 | Acceptance target met on local gfx1100; W7900 rerun remains unverified. One remaining `gguf_k_pack8_prefill_out_kernel<unsigned short,float,6>` in 512/0 is the Q6_K lm-head logits projection (`0.976 ms`), not MoE prefill. 512/128 graph rocprof timed out after 1800 s, so the retained full-run trace is eager-decode for symbol visibility while graph-run wall timing is used for throughput. |
| Qwen3.5-0.8B GGUF + raw tensor microbench | gguf_q4_k_m | task #10 P8.2 dense Q4_K WMMA prefill diagnostic | Raw dense Q4_K WMMA kernels from tasks #7-#9 benchmarked on Qwen3.5-0.8B-shaped 512-row prefill projections. Actual GGUF tensor microbench loads layer-0 `attn_gate.weight` and `ffn_gate.weight`/`ffn_up.weight` raw `block_q4_K` bytes and routes through `launch_gguf_linear` / `launch_gguf_linear_pair` with `use_wmma_prefill={False,True}`. Also ran the real Qwen3.5-0.8B-Q4_K_M 512/0 resident bench to verify full-model exercise. | `status=diagnostic_retained_raw_q4k_wmma_fast_full_model_not_yet_exercised`, `performance_claim=true`; correctness already gated by task #8 (`tests/test_gguf_q4_k_wmma_prefill.py`, 51 tests) and adjacent suite 158 passed. rocprof confirms targeted raw tensor runs replace `gguf_q4_k_prefill_out_kernel` with `gguf_q4_k_prefill_wmma_kernel` / `gguf_q4_k_prefill_dual_wmma_kernel`. Real full-model 512/0 shows **zero** Q4_K WMMA dispatches because all 98 dense 2D Q4_K tensors materialize as `q4_k_pack8`; qwen35moe Q4_K tensors are rank-3 selected experts and need P8.4 selected-MoE WMMA. | Actual GGUF `attn_gate` raw single: `5.236 -> 0.378 ms` (`13.87x`, tok/s `97.8k -> 1.356M`); actual GGUF `ffn_gate+ffn_up` raw dual: `15.604 -> 0.540 ms` (`28.88x`, tok/s `32.8k -> 947.5k`). rocprof targeted dual: `23.903 ms / 2` decode-shaped dispatches -> `0.345 ms / 1` dual WMMA dispatch. Real full-model 512/0: `3066.14 -> 3081.98 tok/s` (`+0.52%`, noise/mostly Q8_0 WMMA); total Q4 pack8 prefill bucket unchanged `61.60 -> 61.79 ms` (single-pack8 sub-bucket `24.43 -> 24.62 ms`), Q4 WMMA `0` dispatches. | Raw tensor bench memory unchanged: single `4.125 MiB`, dual `11.938 MiB` owned input+weights+outputs. Full-model tracked peak unchanged `0.955737 GiB`; HIP sampled `1.201 -> 1.203 GiB`. | [`2026-05-18-hipengine-p8_2-dense-q4k-wmma-prefill-diagnostic.json`](results/2026-05-18-hipengine-p8_2-dense-q4k-wmma-prefill-diagnostic.json) | 2026-05-18 | P8.2 raw kernel is performance-positive, but full-model dense Q4_K is still blocked by materialization policy (`q4_k_pack8` fallback). Do not count this toward qwen35moe P8 acceptance; next meaningful qwen35moe lever is P8.4 selected Q4_K MoE dual WMMA, followed by P8.5 Q5_K/Q6_K selected WMMA. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #5 P8.1 Q8_0 batched WMMA prefill: 512/0 | Landed the first kernel from the docs/reference/GGUF.md P8 plan: `gguf_q8_0_prefill_wmma_kernel<scalar_t,out_t,TM,TN>` mirroring `awq_fusedw4_prefill_fp16_kernel` from `paro_awq_gemv.hip` with Q8_0 dequant in the inner K-loop. Wired into `gguf_linear.py` behind a three-axis opt-in (env `HIPENGINE_GGUF_WMMA_PREFILL=1`, `PrefillConfig.use_wmma_prefill`, `use_wmma_prefill=` per-call kwarg, plus a `set_wmma_prefill_enabled` / `wmma_prefill_session` session toggle). Default behavior unchanged; rows>1 Q8_0 still falls back to the decode-shaped `prefill_*` aliases unless the opt-in fires. Q4_K/Q5_K/Q6_K selected MoE bucket is NOT touched (P8.2/P8.4/P8.5 are the next levers). | `status=partial_optimization_retained_unblocked`, `performance_claim=true`; 69 tests in `tests/test_gguf_q8_0_wmma_prefill.py` pass on W7900 (bf16→f32 max|d| < 1.2e-6 vs `cpu_reference.gguf_q8_0_gemv`), 100 passed across the P8 + GGUF GEMV test files; dispatch unit tests `21 passed` across the opt-in matrix; rocprof confirms `gguf_q8_0_prefill_wmma_kernel<unsigned short, unsigned short, ...>` appears 250 times. | 512/0 3-run median wall-clock prefill: baseline `107.176 tok/s` (4.777 s) → WMMA `172.822 tok/s` (2.963 s), `+61.25%` / `-1814.6 ms`. Total prefill kernel time: `4768.0 → 2953.6 ms` (`-38.05%`). Q8_0 dense/shared bucket: `1929.244 ms / 251 dispatches` (decode-shaped `gguf_k_prefill_out_kernel` + pack8 family) → `81.133 ms / 250 dispatches` (`gguf_q8_0_prefill_wmma_kernel`), a `-95.8%` kernel-time reduction on that bucket. One lingering `1.24 ms` `gguf_k_pack8_prefill_out_kernel<unsigned short, float, 8>` dispatch remains: that is the Q8_0 lm-head logits f32-output projection (not a regression). Selected MoE bucket (`2102.5 → 2119.9 ms`, +0.83% noise) and GDN recurrent (`663.0 → 676.4 ms`, +2% noise) unchanged as expected. P8 plan acceptance floor (≤1500 ms total prefill kernel time) NOT yet met because the Q4_K/Q5_K/Q6_K selected MoE bucket is the dominant cost. | `20.886 GiB` tracked peak unchanged on both runs; `21.342 → 21.344 GiB` HIP sampled (⁺0.01%). No new resident weight repack (raw GGUF stays as-is; dequant happens in registers inside the K-loop). | [`2026-05-18-hipengine-qwen36-35b-a3b-q4km-prefill-q8-wmma-p8_1.json`](results/2026-05-18-hipengine-qwen36-35b-a3b-q4km-prefill-q8-wmma-p8_1.json) | 2026-05-18 | P8 plan partially closed by P8.1. Next: P8.2 (Q4_K dense single + dual WMMA prefill), P8.4 (Q4_K dual selected MoE WMMA prefill, uses existing `qwen35_moe_group_*` scheduling kernels), P8.5 (Q5_K/Q6_K selected WMMA prefill). With those three landing, the selected-MoE 2102 ms bucket and the dense Q4_K share should both collapse and put total prefill kernel time under the 1500 ms acceptance floor. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #63 partial decode optimization: raw pack8 + dual selected | Added correctness-safe raw-byte pack8 decode dispatch for GGUF Q8_0/Q5_K/Q6_K, Q4_K raw selected gate+up dual decode kernel, and Q8_0 raw shared gate+up dual dispatch while preserving graph replay and raw-weight residency. Q4 raw selected pack8 was tested but not used because it was slower; Q4 dual is decode-only (`x_rows==1`) because using it in bulk prefill slowed prefill. | `status=partial_optimization_retained_blocked`, `performance_claim=true`; targeted kernel/runtime tests `11 passed`, public qwen35moe `LLM.generate()` gate passed (`izio.`, IDs `[43482,13]`, no `torch`), bulk parity exact (`serial/default/native/fast` token `4469`, KL/max diff `0`), benchmark final logits finite and final token `11` in all runs. | 512/128 graph replay medians: prefill/decode `107.001/62.526 tok/s`; decode improves `49.864 -> 62.526 tok/s` (`+25.39%`, `20.05 -> 15.99 ms/token`) and prefill `99.898 -> 107.001` (`+7.11%`) vs task #62 baseline, but still `-37.47%` vs 100 tok/s floor and `-46.12%` vs PARO `116.05`. Final rocprof decode delta: Q4 selected dual gate/up `742.7 ms` (`28.6%`, 40 dispatch/token), Q8 raw-pack8 `471.0 ms` (`18.1%`, 170 dispatch/token) plus Q8 dual `57.3 ms`, Q5 selected raw-pack8 `363.5 ms`, full-attn/cache `348.8 ms`, lm-head Q6 raw-pack8 `198.1 ms`. | peak unchanged at `20.886 GiB` tracked / `21.346 GiB` HIP sampled; raw-pack8 kernels do not require the 23.8 GiB expert sidecar cache. | [`2026-05-17-hipengine-qwen36-35b-a3b-q4km-decode-pack8-raw-partial.json`](results/2026-05-17-hipengine-qwen36-35b-a3b-q4km-decode-pack8-raw-partial.json) | 2026-05-17 | Task #63 remains open: retained improvement is meaningful but target is not met. Remaining blockers are resident packed Q4 expert decode within the 24 GiB budget, grouped/tiled selected-MoE decode, named Q8 subfamily profiling/optimization, and then attention/cache if still material. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #62 512/128 decode profile after fast prefill | Reran 512/128 wall-clock decode with graph replay (`measured_runs=3`), eager decode without graph replay, graph replay granularity `steps_per_replay={1,2,4,8,16}`, and rocprof kernel traces. Because rocprof graph replay for 64/128 tokens timed out, the retained kernel profile uses a 512/128 eager trace for exact dispatch counts plus a 512/16 graph trace to verify the same per-token kernel DAG; decode deltas subtract a 512 prefill-only trace by kernel name. | `status=diagnostic_retained_blocked`, `performance_claim=false`; public qwen35moe `LLM.generate()` gate passed (`izio.`, IDs `[43482,13]`, no `torch`), bulk parity exact (`serial/default/native/fast` token `4469`, KL/max diff `0`), benchmark final logits finite and final token `11` for graph/eager/granularity runs. | Graph replay 512/128 median decode `49.864 tok/s` (`20.05 ms/token`, stdev `0.073%`), `-50.14%` vs 100 tok/s floor, `-57.03%` vs PARO `116.05`, `-41.67%` vs llama.cpp HIP Q4_K_M `85.487`; eager decode `6.470 tok/s`, so graph replay is `7.71x` faster. steps/replay `1..16` stays `49.735..49.866 tok/s` while capture grows `0.160 -> 2.405 s`. rocprof 128-token decode delta: selected expert Q4/Q5/Q6 `1279 ms` (`37.6%`, 120 dispatches/token), dense/shared Q8_0 `1003 ms` (`29.5%`, 250 dispatches/token), lm-head Q6_K `397 ms` (`11.7%`, 1 dispatch/token), full-attn/cache `332 ms` (`9.7%`, 50 dispatches/token). | graph path peak `20.886 GiB` tracked / `21.346 GiB` HIP sampled; no material decode allocation growth beyond graph recording buffers. Memory headroom is not the immediate 512/128 decode limiter, but remains too small for duplicate raw+packed expert residency. | [`2026-05-17-hipengine-qwen36-35b-a3b-q4km-decode-profile-diagnostic.json`](results/2026-05-17-hipengine-qwen36-35b-a3b-q4km-decode-profile-diagnostic.json) | 2026-05-17 | Blocker: graph replay removes most host overhead but device work still needs ~2.0x to hit 100 tok/s. Prioritize selected-MoE decode, Q8_0 dense/shared GEMV, and Q6_K lm-head/output projection; graph-launch granularity, argmax, and memory are not primary blockers at 512 context. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #61 PARO-range 512/128 blocker profile | Primary loop reran the default fast-bulk 512/128 benchmark (`measured_runs=3`) and rocprof prefill-only traces for both raw default and opt-in expert sidecar paths. A rejected wrapper probe changed `gguf_k_gemv` default reductions from 128 to 256 threads but was reverted before throughput benchmarking because deterministic probe token changed `4469 -> 451`. | `status=diagnostic_retained_blocked`, `performance_claim=false`; public qwen35moe `LLM.generate()` gate passed (`izio.`, IDs `[43482,13]`, no `torch`), bulk parity probe exact (`serial/default/native/fast` token `4469`, KL/max diff `0`), 512/128 benchmark final logits finite with final token `11` in all runs. | Raw fast-bulk default 512/128 median prefill/decode `99.920/49.857 tok/s` (stdev `0.10%/0.05%`), `-95.0%` vs the 2000 tok/s floor, `-96.29%` vs PARO `2696.4`, `-95.90%` vs llama.cpp HIP Q4_K_M `2436.049`; sidecar 512/128 one-run `62.400/49.484`, `-37.55%` vs raw. rocprof prefill-only raw wall/kernel `5124/5114 ms`: Q8_0 dense row-GEMV `1931 ms` (`37.8%`), selected expert row-GEMVs `2441 ms` (`47.7%`), GDN recurrent `664 ms` (`13.0%`), full attention `<1%`. | raw peak `20.886 GiB`, HIP sampled `21.346 GiB`; sidecar peak `21.511 GiB` and alloc/free churn `44.7/23.8 GiB` in one prefill because sidecars are copied transiently beside raw resident weights. | [`2026-05-17-hipengine-qwen36-35b-a3b-q4km-512-128-paro-blocker-profile.json`](results/2026-05-17-hipengine-qwen36-35b-a3b-q4km-512-128-paro-blocker-profile.json) | 2026-05-17 | Blocker: current GGUF prefill is row-GEMV-bound. Hitting 2000 tok/s needs matrix-tiled/dequant+GEMM Q8_0/Q5_K/Q6_K prefill plus grouped/tiled selected-MoE and a sidecar residency policy that avoids duplicate raw+packed experts; attention is not the limiting factor. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | task #60 expert pack8 sidecar kernels: 512/128 | Opt-in `--use-expert-sidecar` bulk prefill consumes explicit `gguf_expert_pack8_v1` sidecars through registered `moe_linear` kernels for Q4_K/Q5_K/Q6_K selected expert rows; raw GGUF fallback remains default and native row-serial attention remains diagnostic. Full sidecar cache is explicit under `/tmp/hipengine-task60-sidecar` (120 `.npz`, 23.844 GiB) and not committed. | `status=diagnostic_retained_blocked`, `performance_claim=false`; synthetic tests pass for Q4/Q5/Q6 and real layer-34 gate/up/down plus Q4 dual gate+up are bit-exact vs raw selected kernels; 4-token full raw-vs-sidecar prefill is exact (`KL=0`, token `4469`); rocprof shows `gguf_expert_pack8_selected_prefill_kernel` and `gguf_expert_pack8_q4_dual_selected_prefill_kernel`; public qwen35moe `LLM.generate()` smoke still passes (`izio.`, IDs `[43482,13]`, no `torch`). | Sidecar path 512/128 prefill/decode `62.458/49.539 tok/s`: `+303.8%` vs old native row baseline `15.469`, but `-37.5%` vs current raw fast-bulk default `99.941` and `-97.4%` vs llama.cpp HIP Q4_K_M; default raw path rerun stays `99.941/49.850`. | tracked peak sidecar `21.511 GiB` vs raw default `20.886 GiB`; transient sidecar copies allocate/free ~25.6 GiB during prefill because raw GGUF weights and full packed sidecars cannot both stay resident on the 24 GiB gfx1100 card. | [`2026-05-17-hipengine-qwen36-35b-a3b-q4km-expert-pack8-sidecar-diagnostic.json`](results/2026-05-17-hipengine-qwen36-35b-a3b-q4km-expert-pack8-sidecar-diagnostic.json) | 2026-05-17 | Blocker for task #61: correctness-safe pack8 sidecar kernels exist, but performance needs grouped-by-expert/tiled reuse or a memory policy that avoids duplicate raw+sidecar residency before sidecars can replace the raw selected GEMV default. |
| Qwen3.6-35B-A3B GGUF | gguf_q4_k_m | qwen35moe fast-bulk default progress: 512/128 + 4K/128 | `scripts/qwen35_gguf_bench.py` with delegated/default prefill (`use_bulk_prefill=null`, `bulk_prefill_attention_mode=bulk`); c=1 resident session, repeated token id `9707`, fully bulk attention+MoE/FFN, graph replay decode enabled, cached builds, one measured run per shape | `status=diagnostic_retained`, `performance_claim=false`; selected Q4_K/Q8_0/Q5_K/Q6_K smoke bit-exact vs CPU BF16 expectation, public qwen35moe correctness gate passed (`Hello -> izio.`, IDs `[43482,13]`, external `llama-tokenize`, finite logits argmax `43482`, no `torch` import); parity probe has serial/default/native/fast-bulk exact (`KL=0`, max logit abs `0`, no hidden drift on probe) and `fast_bulk_attention_default_allowed=true`; benchmark shape final logits finite | 512/128 prefill/decode `99.851/49.798 tok/s`; 4K/128 `77.921/33.168`; vs prior parity-safe native-attention default row `+545%/-0.0%` at 512 and `+449%/+0.0%` at 4K, but still vs retained PARO `-96.30%/-57.09%` and `-97.16%/-70.66%` | tracked/owned peak: 512 `20.886 GiB`, 4K `22.122 GiB`; HIP phase-sampled peak `21.344/22.652 GiB` on the attached RX 7900 XTX/gfx1100 card | [`2026-05-17-hipengine-qwen36-35b-a3b-q4km-fast-bulk-default-promoted-diagnostic.json`](results/2026-05-17-hipengine-qwen36-35b-a3b-q4km-fast-bulk-default-promoted-diagnostic.json), [`2026-05-17-hipengine-qwen36-35b-a3b-q4km-bulk-parity-diagnostic.json`](results/2026-05-17-hipengine-qwen36-35b-a3b-q4km-bulk-parity-diagnostic.json), [`2026-05-17-hipengine-qwen36-35b-a3b-q4km-linear-recurrent-parity-fixed-diagnostic.json`](results/2026-05-17-hipengine-qwen36-35b-a3b-q4km-linear-recurrent-parity-fixed-diagnostic.json) | 2026-05-17 | Task #55 remains open: fast-bulk is now the qwen35moe long-prompt default, but matching PARO still needs grouped/packed MoE or GGUF-to-packed sidecars, then decode profiling/optimization. Comparisons to retained W7900 PARO/llama.cpp rows are directional, not strict same-card claims. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | parity benchmark: 512/128 + 4K/128 | `scripts/qwen35_gguf_bench.py`; resident token-serial prefill, multi-page resident KV/scratch capacity, one-step HIP decode graph replay with graph capture excluded; repeated token id `9707`, one warmup run, three measured runs, cached builds | `status=diagnostic_retained`, `performance_claim=false`; decode graph smoke passed (`KL=0`, graph/eager IDs `[220,16,13,271]`), public E2E Q4_K_M passed with no torch import, benchmark shape final logits finite in all runs, targeted tests `10 passed` | medians: 512/128 prefill `16.346 tok/s`, decode `171.844 tok/s`; 4K/128 prefill `16.196`, decode `83.838`; stdev <0.3% for prefill/decode; versus 35B-family baselines, prefill remains ~99% lower while 512 decode is faster only because the model is 0.8B | tracked/owned peak: 512 `0.568 GiB`, 4K `0.610 GiB`; HIP phase-sampled peak `0.832/0.895 GiB` on the attached RX 7900 XTX/gfx1100 card | [`2026-05-17-hipengine-gguf-q4km-parity-benchmark-diagnostic.json`](results/2026-05-17-hipengine-gguf-q4km-parity-benchmark-diagnostic.json) | 2026-05-17 | Retained as the pre-bulk diagnostic baseline; superseded for Q4_K_M throughput by the accepted bulk-prefill rows above. |
| z-lab/Qwen3.6-27B-PARO | w4_paro | gfx1100 dense: 512/128 and 4K/128 c=1 | dense PARO MLP + AOTriton prefill; graph replay decode; 4K uses default >1K chunks `1024/1024/4096/1024/1024` | `status=diagnostic_retained`, `performance_claim=false`; prefill sample logits finite and graph/eager generated tokens match on repeated-token prompt, but no committed 27B KL/top-1 oracle or full `finite_prefill_logits` field yet | graph single-run: 512/128 `630.739` prefill / `32.955` decode; 4K/128 `631.673` / `29.567` tok/s; eager comparison decode `32.013` and `28.777` tok/s | tracked peak `24.233 / 26.839 GiB`, after-load tracked `23.788 / 24.083 GiB`, hipMemGetInfo sampled peak `24.925 / 25.926 GiB`; both full-model rows exceed the 24 GiB tracked-peak gate but fit W7900 | [`2026-05-18-hipengine-gfx1100-qwen36-27b-paro-diagnostic.json`](results/2026-05-18-hipengine-gfx1100-qwen36-27b-paro-diagnostic.json) | 2026-05-18 | W7900/gfx1100 run on commit `0d08b279`; single-run diagnostic only pending repeated stats and a 27B correctness oracle. |
| Qwen3.5-35B-A3B-PARO | w4_paro | INT8 KV quality/perf comparison: BF16 vs `int8_per_token_head`, 128K/128, max_layers=40 | W7900/gfx1100, AOTriton prefill threshold 512, graph replay decode, long-context chunks `1024/1024/4096/1024/1024`; INT8 retained prefill uses a temporary BF16 oracle K/V cache, writes retained INT8 K/V plus FP16 per-token-head scales, then releases prefill workspace before decode | `status=diagnostic_retained`, `performance_claim=false`; INT8 layer HIP gate accepted, E2E fixture gate `max_kl=0.015328`, top-1 `100%`, generated IDs match, 128K preview tokens match | BF16 `1021.180 / 63.299 tok/s`; INT8 `1011.064 / 61.275 tok/s` (`-0.99% / -3.20%`) | BF16 tracked/sampled peak `23.288 / 22.410 GiB`; INT8 `24.545 / 21.170 GiB` (tracked rises from transient BF16 oracle, sampled drops `1.240 GiB`); retained KV total `2.690 -> 1.355 GB`, INT8 payload `1.0 B/element` + `10.506 MB` scales, no persistent BF16 shadow | [`2026-05-18-hipengine-qwen35-int8-kv-128k-quality-perf-diagnostic.json`](results/2026-05-18-hipengine-qwen35-int8-kv-128k-quality-perf-diagnostic.json) | 2026-05-18 | rocprof selected-region evidence: prefill INT8 writer 320 calls avg `54.8 us`; decode INT8 GQA 160 calls avg `621.5 us`, reduce-gate avg `159.3 us`, decode append writer avg `4.36 us`. Diagnostic because resident-runner throughput is not yet a public `LLM.generate()` accepted row. |
| Qwen3.5-35B-A3B-PARO | w4_paro | INT8 KV 256K/128 AOTriton query-reuse + q3072 capacity diagnostic, max_layers=40 | W7900/gfx1100, AOTriton prefill threshold 512, graph replay decode, long-context chunks `1024/1024/3072/1024/1024`; prefill uses one lazy full-prompt hidden buffer released before decode, token-1 decode scratch is freed before bulk prefill, linear-prefill scratch is released before full-attn prefill, and AOTriton BF16 query input reuses caller-owned prefill scratch; BF16 oracle K/V workspace is still reused across full-attn layers | `status=diagnostic_retained_followup_remaining`, `performance_claim=false`; run completed, INT8 layer HIP gate accepted, E2E fixture gate `max_kl=0.015328`, top-1 `100%`, generated IDs match, no-shadow audit passed | INT8 `651.636 / 40.827 tok/s` (diagnostic only; `+4.95%/+0.03%` vs scratch-release run) | sampled HIP peak `22.013 GiB` and tracked peak `23.766 GiB` both pass the 24 GiB-class target; tracked drops from `24.351 GiB` scratch-release / `25.700 GiB` blocked; retained KV total `2.708 GB` (`2.687 GB` payload at `1.0 B/element` + `20.992 MB` scales), no persistent BF16 shadow | [`2026-05-18-hipengine-qwen35-int8-kv-aotriton-query-reuse-diagnostic.json`](results/2026-05-18-hipengine-qwen35-int8-kv-aotriton-query-reuse-diagnostic.json); supersedes [`scratch-release`](results/2026-05-18-hipengine-qwen35-int8-kv-scratch-release-diagnostic.json) / [`single-buffer`](results/2026-05-18-hipengine-qwen35-int8-kv-256k-single-buffer-capacity-diagnostic.json) / [`blocked`](results/2026-05-18-hipengine-qwen35-int8-kv-256k-capacity-blocked.json) | 2026-05-18 | Persistent full-prompt prefill double buffer is gone and tracked high-water is now under 24 GiB. Future project: stream/remove the transient BF16 INT8-prefill oracle without regressing E2E correctness. |
| shisa-ai/Qwen3.6-35B-A3B-PARO-packed | w4_paro | gfx1151 TUI chunk256 sweep: 512/128, 4K/128, 32K/128, 128K/128, plus 4K/4K c=1 | packed PARO sidecars, `hip_gfx1151`, graph replay decode, AOTriton threshold 512; 256-row prefill chunks for linear/MoE/full-attn surfaces | `status=diagnostic_retained`, `performance_claim=false`; generated previews finite/repeated token `9707`, but no shisa KL/top-1 gate yet | hipEngine prefill/decode tok/s: 512/128 `983.206 / 62.060`, 4K/128 `1029.402 / 63.605`, 32K/128 `792.296 / 50.629`, 128K/128 `413.489 / 30.245`, 4K/4K `1001.266 / 62.438`; upstream llama.cpp HIP: `1058.738 / 50.537`, `1004.220 / 49.379`, `735.534 / 43.435`, `376.070 / 31.286`, `990.726 / 49.071`; upstream Vulkan: `638.008 / 57.615`, `595.400 / 55.027`, `407.984 / 44.576`, `181.453 / 26.935`, `590.391 / 54.241` | hipEngine tracked peak `17.997 / 18.097 / 18.909 / 21.877 / 18.210 GiB`; Strix Halo sysfs/rocm-smi expose only a 512 MiB aperture, so llama.cpp peak sampling is invalid and omitted from compare-table output | [`chunk256 hipEngine`](results/2026-05-17-hipengine-gfx1151-shisa-qwen36-packed-chunk256-sweep-diagnostic.json), [`llama.cpp upstream`](results/2026-05-17-llamacpp-upstream-gfx1151-qwen36-gguf-rerun-diagnostic.json), [`prior default`](results/2026-05-17-hipengine-gfx1151-shisa-qwen36-packed-canonical-sweep-diagnostic.json) | 2026-05-17 | TUI/headless Strix Halo (`Radeon 8060S`, ROCm 7.13). chunk256 fixes the 4K prefill gap: hipEngine now beats upstream HIP prefill at 4K/32K/128K/4K4K and decode except 128K; diagnostic only pending correctness/repetition. |
| Qwen3.5-35B-A3B-PARO | w4_paro | gfx1151 MoE: 512/128, 4K/128, 4K/4K c=1 | AOTriton prefill; graph replay decode for 512/128 and 4K/128; eager decode for 4K/4K | `status=diagnostic_retained`, `performance_claim=false`; max-layer smoke/generated logits finite, but no current gfx1151 KL/top-1 gate in this pass | single-run: 512/128 `450.436` prefill / `44.393` decode; 4K/128 `495.460` / `49.458`; 4K/4K eager `494.467` / `45.522` tok/s | tracked peak `18.587 / 20.458 / 20.572 GiB`; hipMemGetInfo sampled peak `18.564 / 19.034 / 19.152 GiB` | [`2026-05-17-hipengine-qwen35-35b-qwen36-27b-gfx1151-diagnostic.json`](results/2026-05-17-hipengine-qwen35-35b-qwen36-27b-gfx1151-diagnostic.json) | 2026-05-17 | 4K/4K graph replay timed out at 3600s with no JSON, so eager is reported for that row; shared/busy gfx1151 GPU, single-run diagnostic only. |
| Qwen3.6-27B-PARO | w4_paro | gfx1151 dense: 512/128, 4K/128, 4K/4K c=1 | dense PARO MLP + AOTriton prefill; eager decode; 4K rows use 1024-row prefill chunking | `status=diagnostic_retained`, `performance_claim=false`; max-layer smoke/generated logits finite, but no committed 27B KL/top-1 oracle yet | single-run: 512/128 `86.568` prefill / `10.385` decode; 4K/128 chunked `98.190` / `9.724`; 4K/4K chunked `96.988` / `8.777` tok/s | tracked peak `26.484 / 27.223 / 27.557 GiB`; hipMemGetInfo sampled peak `27.258 / 27.692 / 28.032 GiB` | [`2026-05-17-hipengine-qwen35-35b-qwen36-27b-gfx1151-diagnostic.json`](results/2026-05-17-hipengine-qwen35-35b-qwen36-27b-gfx1151-diagnostic.json) | 2026-05-17 | Unchunked 4K prefill hit GPU memory-access faults; chunked 4K rows completed. Shared/busy gfx1151 GPU, single-run diagnostic only. |
| Qwen3.5-0.8B-PARO | w4_paro | gfx1151 dense-text bring-up: 512/128, 4K/128, 4K/4K c=1 | dense PARO MLP + AOTriton prefill; eager decode (`--no-graph-replay-decode`) | `status=diagnostic_retained`, `performance_claim=false`; dense layout checks pass and generated logits finite, but no KL/top-1 oracle yet | single-run: 512/128 `703.238` prefill / `122.141` decode; 4K/128 `1556.392` / `113.403`; 4K/4K `1969.160` / `105.103` tok/s | tracked peak 512 `1.322 GiB`, 4K/128 `2.214 GiB`, 4K/4K `2.280 GiB`; hipMemGetInfo sampled peak `1.445/1.665/1.735 GiB` | [`2026-05-17-hipengine-qwen35-08b-gfx1151-dense-diagnostic.json`](results/2026-05-17-hipengine-qwen35-08b-gfx1151-dense-diagnostic.json) | 2026-05-17 | 4K/128 graph replay blocked/hung in clean reruns, so table reports eager decode; shared/busy gfx1151 GPU, single-run diagnostic only. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D3.1-D3.3 long-context grouped-GQA decode: 32K/128 + 128K/128, max_layers=40 | Default split decode now uses the grouped-GQA producer for Qwen3.5 GQA (`HIPENGINE_PAGED_ATTN_GQA_GROUPED_CTX=1`) when splits/context warrant it, keeps the no-effective-cap split policy (`HIPENGINE_PAGED_ATTN_MAX_SPLITS=4096`), and lowers paged split-decode threshold to `1024`; opt-outs cover grouped GQA, old threshold, and 512 split cap | `status=diagnostic_retained`, `performance_claim=false`; GQA smoke matches NumPy/warp oracle (`gqa_max_abs=4.1e-08`, BF16 gated mismatch `0`), decode graph fixture passed (`final_kl=0`, generated/expected match), 1024 E2E sanity passed | grouped-GQA opt-out -> default decode: 32K/128 `70.064 -> 99.560 tok/s` (+42.1%), 128K/128 `30.789 -> 63.368` (+105.8%); forced split cap 512 rejected at 128K (`63.368 -> 62.647`, -1.14%); 1K/128 old threshold 4096 -> default 1024 `92.486 -> 113.242` (+22.4%); warmup-4 512/4K decode within 1% vs D1.5 baseline | tracked peak stays under guardrails: 32K `20.320 GiB` (A.3 <=20.69), 128K `23.288 GiB` (A.4 <24); cap512 saved only `0.034 GiB` at 128K | [`2026-05-17-hipengine-qwen35-d31-d33-grouped-gqa-long-context-diagnostic.json`](results/2026-05-17-hipengine-qwen35-d31-d33-grouped-gqa-long-context-diagnostic.json) | 2026-05-17 | Retain grouped-GQA and threshold defaults. Still diagnostic because resident-runner throughput is not yet a public `LLM.generate()` accepted row. |
| shisa-ai/Qwen3.6-35B-A3B-PARO-packed | w4_paro | gfx1100 packed default >1K chunk policy refresh: 512/128 + 4K/128 + 32K/128 + 128K/128, max_layers=40 | Packed-only PARO sidecars on W7900/gfx1100, `shared_expert_format=packed_paro_w4`, graph replay decode, AOTriton threshold 512; default auto chunk policy keeps 512 unchunked and resolves >1K prompts to `1024/1024/4096/1024/1024` | `status=diagnostic_retained`, `performance_claim=false`; generated previews repeat token `9707`; no shisa KL/top-1 gate yet; legacy shared-expert comparison remains available from the previous refresh artifact | packed prefill/decode tok/s: 512 `2500.565 / 111.516`, 4K `2899.685 / 113.094`, 32K `2115.050 / 97.594`, 128K `1054.291 / 62.027`; vs previous packed refresh, 4K prefill `2711.013 -> 2899.685` (+6.96%) while 512/32K/128K are within single-run noise | tracked peak `18.123 / 19.455 / 20.267 / 23.235 GiB`; 4K peak drops `19.995 -> 19.455 GiB` from the now-default chunk policy | [`2026-05-18-hipengine-gfx1100-shisa-qwen36-packed-gt1k-default-diagnostic.json`](results/2026-05-18-hipengine-gfx1100-shisa-qwen36-packed-gt1k-default-diagnostic.json), previous legacy/packed refresh [`2026-05-17-hipengine-qwen36-shisa-packed-vs-legacy-refresh-diagnostic.json`](results/2026-05-17-hipengine-qwen36-shisa-packed-vs-legacy-refresh-diagnostic.json) | 2026-05-18 | Keep packed as default A for gfx1100 compare tables; update `scripts/qwen35_compare_tables.py --target shisa` to these rows. Diagnostic only pending shisa E2E correctness/repetition gates. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D2.1 Marlin-K qweight-neutral decode: 512/128 + 4K/128, max_layers=40 | Default `HIPENGINE_PARO_MARLIN_K_REPLACE=1` materializes `qweight_mk` as the canonical non-expert W4 buffer, exposes a zero-copy `qweight_pack8_decode` view for prefill/fused pack8 paths, and dispatches rows==1 single GEMV to `gemv_paro_marlin_k_fma_fp16`; env `0` is the pack8/raw-qweight fallback | `status=diagnostic_retained`, `performance_claim=false`; native fixture gate passed (`max_kl=0.0396`, top-1 `100%`), decode graph/eager gate passed (generated IDs match fixture, final KL `0`), unit tests/smoke pass; rocprof confirms `gemv_paro_marlin_k_fma_kernel<_Float16>` | 3-run medians, Marlin-K vs fallback decode: 512 `109.061 -> 115.137 tok/s` (+5.57%), 4K `110.088 -> 116.263` (+5.61%); prefill also nudges up `2209.588 -> 2231.018` (+0.97%) and `2436.294 -> 2468.623` (+1.33%) because duplicate prepared qweights are removed | tracked peak drops by `0.411 GiB` at both shapes: 512 `18.587 -> 18.176 GiB`, 4K `20.458 -> 20.047 GiB`; stays below 24 GiB guardrail | [`2026-05-17-hipengine-qwen35-d21-marlin-k-qweight-neutral-diagnostic.json`](results/2026-05-17-hipengine-qwen35-d21-marlin-k-qweight-neutral-diagnostic.json) | 2026-05-17 | Retain default. Still diagnostic because hipEngine has no accepted public `LLM.generate()` throughput row; resident runner is the Qwen3.5/PARO measurement surface. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D5.1 GDN recurrent decode vec8/occupancy audit: `qwen35_gdn_recurrent_rmsnorm_gate_lowp_kernel` at c=1 Qwen3.5 shape | Synthetic decode-shape rocprof probe for BF16/FP16 lowp variants plus static source audit; no kernel/runtime default changes | `status=diagnostic_retained_stop_condition`, `performance_claim=false`; micro smoke max abs `2.98e-08/1.49e-08`, graph fixture gate passed (`final_kl=0`, generated match), GDN plan tests pass | no throughput change retained; M.4 shows GDN decode at `5.23%/5.39%/4.84%` of kernel time with 30 calls/token. Probe medians after warmup: BF16 `8.760 us`, FP16 `8.720 us`; rocprof metadata `VGPR=56`, `Scratch_Size=0`, workgroup `128`, grid work-items `4096`; wrapper dynamic shared for the actual shape is `3072 B` | neutral/no new buffers | [`2026-05-17-hipengine-qwen35-d51-gdn-decode-audit.json`](results/2026-05-17-hipengine-qwen35-d51-gdn-decode-audit.json) | 2026-05-17 | Stop condition: current kernel already has vec8 head-k loops, 128 threads exactly cover 128 value lanes, and occupancy metadata is clean; reopen only for parent-proven multi-value/thread or barrier-reduced GDN R&D with correctness proof. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D5.2 W8A16 decode kernel tile/occupancy audit: lm-head and legacy shared-expert decode shapes | Synthetic decode-shape rocprof probe for `w8a16_linear_kernel` and `w8a16_linear_lowp_out_kernel`; no fused lm-head/argmax changes | `status=diagnostic_retained_stop_condition`, `performance_claim=false`; py_compile passes; M.4 graph profile shows W8A16 at ~16% short-context kernel time; ISA metadata has no spills/scratch | no throughput change retained; thread probes keep defaults: lm-head 128 threads median `674.285 us` vs 64 `688.765`, 256 `913.247`, 512 `1753.732`; shared lowp keeps 64 threads (`3.220/3.440 us` gate-up/down medians) while larger workgroups regress; fused c=1 shared gate/up+SiLU probe rejected (`~5.040 us` best vs generic lowp + measured SiLU `~4.5 us`) | n/a; confirms no new W8A16 shadow/packed-policy change | [`2026-05-17-hipengine-qwen35-d52-w8a16-decode-audit.json`](results/2026-05-17-hipengine-qwen35-d52-w8a16-decode-audit.json) | 2026-05-17 | Stop condition: W8A16 decode kernels are already occupancy/tile tuned for current shapes; remaining cost is lm-head int8 weight bandwidth plus small-kernel graph/reduction floor. Legacy W8A16 still explains the packed-vs-legacy shared-expert decode tradeoff, but D5.2 found no kernel micro-tune that changes the packed-checkpoint policy. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D1.2 RMSNorm/add-RMSNorm producer fusion profile gate: 512/128 + 4K/128 + 32K/128 selected-region decode profile, max_layers=40 | Proposed producer-into-projection fusion was **not implemented** because current dataflow has no material single-use RMSNorm/add-RMSNorm producer while preserving pack8/repacked layout; defaults stay as separate `paro_rmsnorm_out` / `paro_add_rmsnorm_out` launches | `status=diagnostic_deferred`, `performance_claim=false`; source profile is M.4 `2026-05-17-hipengine-qwen35-rocprof-amdahl-diagnostic.json`; RMSNorm smoke passed BF16/FP16 with zero mismatches; `pytest tests/test_qwen35_rmsnorm_plan.py tests/test_qwen35_paro_layout.py` = 23 passed, decode-state tests = 49 passed | M.4 RMSNorm bucket is only `3.30%/3.37%/2.97%` of decode kernel time at 512/4K/32K. The 40 input RMSNorm calls/token fan out to multiple attention projections; the 40 add-RMSNorm calls/token fan out to router + selected/shared expert paths; final RMSNorm -> lm-head is the only clear single-use slice (~`0.04%` kernel-time upper bound at 512) | neutral/no new buffers | [`2026-05-17-hipengine-qwen35-d12-rmsnorm-producer-fusion-deferred.json`](results/2026-05-17-hipengine-qwen35-d12-rmsnorm-producer-fusion-deferred.json) | 2026-05-17 | Defer/no-op: revisit only after D1.3/D1.6 if a row-staged multi-consumer pack8/W8A16 design can stage RMS once without the D1.1 barrier regression. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D1.3 remaining same-input c=1 projection fusions: 512/128 + 4K/128 + 32K/128 selected-region decode profile, max_layers=40 | Proposed broad same-input pack8 widening was **not implemented** because all material adjacent pairs are already fused or lack a same-input neighbor; defaults stay on existing dual pack8/dense routes | `status=diagnostic_rejected_noop`, `performance_claim=false`; source profile is M.4 `2026-05-17-hipengine-qwen35-rocprof-amdahl-diagnostic.json`; parent docs reject full-attn Q/K/V widening; `pytest tests/test_qwen35_paro_layout.py tests/test_qwen35_decode_state.py` passed (69 tests) | M.4 generic W4 single GEMV is `13.38%/13.56%/11.59%` of decode kernel time, but static inventory attributes only 10 of its 50 calls/token to full-attn V as an unfused same-input slice. Linear QKV/Z, full Q/K, dense A/B, selected gate/up, and shared gate/up are already fused; parent full-Q/K/V widening was correct but slower/no-win (`116.357/107.412` vs retained Q/K `116.721/107.703` tok/s at 512/4K) | neutral/no new buffers | [`2026-05-17-hipengine-qwen35-d13-same-input-projection-fusions-rejected.json`](results/2026-05-17-hipengine-qwen35-d13-same-input-projection-fusions-rejected.json) | 2026-05-17 | Reject D1.3 as a broad no-op: do not add launch-count-only projection widening without arithmetic/data reuse; leave any narrower K/V-specific retest to D1.6. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D1.6 full-attention decode K/V dual-pack8 route: 512/128 + 4K/128 graph replay, max_layers=40 | Opt-in `HIPENGINE_PARO_FULL_ATTN_KV_PACK8_FUSED=1` routes full-attn decode as single Q plus dual K/V into contiguous KV scratch while preserving pack8/repacked qweights; default stays retained Q/K dual + single V | `status=diagnostic_rejected`, `performance_claim=false`; graph fixture gate passed (`final_kl=0`, generated match), tests passed (71), artifact JSON parses | Opt-in vs default decode: 512 `115.495 -> 115.627 tok/s` (`+0.11%`, noise), 4K `117.301 -> 117.053` (`-0.21%`). Prefill is neutral/regressed (`-1.40%` at 512, ~0 at 4K), and tracked peak rises slightly (`+0.0005/+0.0039 GiB`) because of contiguous KV scratch | neutral/slightly higher scratch under opt-in | [`2026-05-17-hipengine-qwen35-d16-kv-pack8-fusion-rejected.json`](results/2026-05-17-hipengine-qwen35-d16-kv-pack8-fusion-rejected.json) | 2026-05-17 | Reject as default: changing Q/K+V to Q+K/V does not reduce launch count and does not produce a robust decode win under graph replay. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D4.2 dispatch/token reduction plan from batched D1.1-D1.6 fusions: 512/128 + 4K/128 + 32K/128 M.4 profile, max_layers=40 | Proposed Vulkan-style batched D1 plan was **not implemented** because D1.2/D1.3/D1.6 provide no dataflow-safe launch-count reduction and the remaining D1 opt-in/countable paths regress or are already defaulted; defaults stay unchanged | `status=diagnostic_rejected_noop`, `performance_claim=false`; source profile is M.4, artifact JSON parses; no runtime/kernel code changed | M.4 reports `877 dispatches/token`; `<700` needs ≥`178` fewer dispatches/token. Safe D1 changes remove `0`; counting rejected D1.1 plus ideal router lands around `807`; adding rejected direct selected-combine still lands around `767`, above target | neutral/no new buffers | [`2026-05-17-hipengine-qwen35-d42-dispatch-cap-rejected.json`](results/2026-05-17-hipengine-qwen35-d42-dispatch-cap-rejected.json) | 2026-05-17 | Reject D4.2 as a batched-D1 plan: reopen only as a new major data-flow design (multi-layer W4/MoE/attention megakernel or scheduler-level graph compaction) with fresh dispatch profiling. |
| Qwen3.5-35B-A3B-PARO | w4_paro | D4.4 `__launch_bounds__` retune after fusion changes: static launch-bound audit plus D1/D2/D5 evidence | Proposed per-kernel launch-bound retune was **not implemented** because no retained default D1 rotation/RMSNorm/projection fusion changes the resource envelope; defaults keep current W4/WMMA/Marlin-K launch bounds and thread guards | `status=diagnostic_deferred_noop`, `performance_claim=false`; artifact generator asserts source launch-bound inventory and wrapper guards; py_compile passed | Current wrappers do not bypass source bounds: pack8/selected/Marlin-K launch ≤128 under `__launch_bounds__(128,4)`, compact WMMA/fusedW4 launch 32 under `__launch_bounds__(32,*)`. D1.1 rotate-staged was correct but regressed; Marlin-K trace is VGPR `104`, scratch `0`, LDS `512`; prior compact-WMMA and fusedW4 stricter-bound trials regressed/spilled | neutral/no new buffers | [`2026-05-17-hipengine-qwen35-d44-launch-bounds-deferred.json`](results/2026-05-17-hipengine-qwen35-d44-launch-bounds-deferred.json) | 2026-05-17 | Defer/no-op: reopen only after a default fusion is retained or parent kernel R&D produces stable launch-bound evidence to port. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | P1.4 selected-MoE compact WMMA threshold sweep: z-lab legacy + shisa stripped-packed 512/128 + 4K/128, plus z-lab 128/256 probes | Default `HIPENGINE_MOE_PREFILL_COMPACT_WMMA_MIN_TOKENS=2` keeps c1 GEMV only for tokens=1/decode and uses grouped compact WMMA for all multi-token single-request prefill; diagnostic threshold `999999` forces c1 GEMV fallback | `status=diagnostic_retained`, `performance_claim=false`; default fixture gate passed (`max_kl=0.0396`, top-1 `100%`), generated IDs match in default-vs-forced GEMV previews but logits differ due selected-MoE order/reduction; tests `41 passed` | default compact WMMA vs forced GEMV prefill: z-lab 512 `2210.372 -> 811.378` fallback (default +172.4%), z-lab 4K `2452.941 -> 813.924` (+201.4%); shisa 512 `2403.645 -> 850.397` (+182.6%), shisa 4K `2664.070 -> 849.221` (+213.7%); z-lab 128/256 still default +106.6%/+147.1%; decode neutral | default peak is higher by grouped metadata/packed buffers but stable: +0.031 GiB at 512, +0.251 GiB at 4K vs GEMV fallback | [`2026-05-17-hipengine-qwen35-qwen36-p14-moe-wmma-threshold-diagnostic.json`](results/2026-05-17-hipengine-qwen35-qwen36-p14-moe-wmma-threshold-diagnostic.json) | 2026-05-17 | Retain threshold=2. The small-prompt probes show no useful GEMV crossover above tokens=1, so P1 threshold work is closed. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | P1.3 shared-expert down+combine prefill prototype: z-lab legacy + shisa stripped-packed 512/128 + 4K/128, max_layers=40 | Legacy W8A16 shared down+combine uses token-tiled kernel (`token_tile=2`) for `tokens >= 2`; existing fused W8A16 down+combine remains fallback / opt-out and preserves precomputed sigmoid/shared-gate/residual semantics. Shisa packed sidecars stay on W4 shared expert + separate batch combine. | `status=diagnostic_retained`, `performance_claim=false`; fixture gate passed (`max_kl=0.0396`, top-1 `100%`), microcheck tile2/tile4 max_abs `0`, rocprof confirms `w8a16_shared_down_combine_residual_fp16_token_tiled_kernel<2>`, tests `40 passed` | two-run medians, tile2 vs previous default: z-lab 512 `+0.93%` prefill / `+0.09%` decode, z-lab 4K `+0.91%` / `-0.14%`; shisa packed 512 `-0.17%` / `+0.25%`, shisa packed 4K `-0.01%` / `-0.00%` (path unaffected/noise); tile4 rejected | tracked peak unchanged: z-lab 512/4K `18.587/20.458 GiB`, shisa 512/4K `18.535/20.406 GiB`; no fp16 shadow weights or dense down scratch | [`2026-05-17-hipengine-qwen35-qwen36-p13-shared-down-combine-token-tile-diagnostic.json`](results/2026-05-17-hipengine-qwen35-qwen36-p13-shared-down-combine-token-tile-diagnostic.json) | 2026-05-17 | Retain legacy prefill default; not a promoted public throughput row. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | P1.2 shared-expert gate/up prefill prototype: z-lab legacy + shisa stripped-packed 512/128 + 4K/128, max_layers=40 | Legacy W8A16 shared gate/up uses token-tiled kernel (`token_tile=2`) only for `tokens >= 1024`; existing fused W8A16 per-token path remains fallback / opt-out. Shisa packed sidecars stay on W4 prefill kernels. | `status=diagnostic_retained`, `performance_claim=false`; fixture gate with threshold forced to 2 passed (`max_kl=0.0396`, top-1 `100%`), microcheck tile2/tile4 max_abs `0`, rocprof confirms `w8a16_shared_gate_up_silu_fp16_token_tiled_kernel<2>`, tests `39 passed` | two-run medians, tile2 vs previous default: z-lab 512 `+0.52%` prefill / `-0.07%` decode, z-lab 4K `+2.16%` / `+0.15%`; shisa packed 512 `-0.10%` / `-0.06%`, shisa packed 4K `-0.19%` / `-0.07%` (path unaffected/noise); tile4 rejected | tracked peak unchanged: z-lab 512/4K `18.587/20.458 GiB`, shisa 512/4K `18.535/20.406 GiB`; no fp16 shadow weights | [`2026-05-17-hipengine-qwen35-qwen36-p12-shared-gate-up-token-tile-diagnostic.json`](results/2026-05-17-hipengine-qwen35-qwen36-p12-shared-gate-up-token-tile-diagnostic.json) | 2026-05-17 | Retain conservative large-prompt legacy default; not a promoted public throughput row. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | P1.1 rocBLAS A/B prefill prototype: z-lab legacy + shisa stripped-packed 512/128 + 4K/128, max_layers=40 | Default row-GEMV pair vs `HIPENGINE_LINEAR_AB_PREFILL_ROCBLAS_MIN_TOKENS=2` routing multi-token `in_proj_a/b` through two `rocblas_gemm_ex` FP16/F32-accum row-major NT GEMMs; decode graph path unchanged | `status=diagnostic_rejected`, `performance_claim=false`; microcheck max_abs `0` vs NumPy for row-major NT wrapper; tests `38 passed`; generated IDs stayed `9707` but logits differed due reduction order; no KL/top-1 gate because perf regressed | rocBLAS vs default prefill: z-lab 512 `2227.421 -> 930.273` (-58.2%), z-lab 4K `2391.477 -> 1996.481` (-16.5%); shisa 512 `2468.194 -> 941.780` (-61.8%), shisa 4K `2677.951 -> 2204.678` (-17.7%); decode neutral/slightly negative | tracked peak unchanged: z-lab 512/4K `18.587/20.458 GiB`, shisa 512/4K `18.535/20.406 GiB` | [`2026-05-17-hipengine-qwen35-qwen36-p11-rocblas-ab-rejected.json`](results/2026-05-17-hipengine-qwen35-qwen36-p11-rocblas-ab-rejected.json) | 2026-05-17 | Reject P1.1 rocBLAS A/B: skinny N=32 projections are faster on current custom row-GEMV kernels. Keep env-off rocBLAS bridge only as diagnostic/prototype surface for wider future shapes. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | W.1 unroll-600 ablation: z-lab legacy + shisa stripped-packed 512/128 + 4K/128, max_layers=40 | Default build profiles vs `HIPENGINE_DISABLE_UNROLL600=1` (strips only `-mllvm -amdgpu-unroll-threshold-local=600`, preserves `-mcumode`); AOTriton threshold 512 + decode graph replay | `status=diagnostic_retained`, `performance_claim=false`; layout probes pass (`legacy_fp16`, `packed_paro_w4`), generated token/logit previews match default vs no-unroll, tests `63 passed`; no KL/top-1 gate in this benchmark-only pass | two-run medians, no-unroll vs default: z-lab 512 `+0.24%` prefill / `+0.08%` decode, z-lab 4K `-0.12%` / `+0.01%`; shisa 512 `+0.23%` / `-0.03%`, shisa 4K `-0.19%` / `-0.20%` | tracked peak unchanged: z-lab 512/4K `18.587/20.458 GiB`, shisa 512/4K `18.535/20.406 GiB`; hot-library metadata `private_segment_fixed_size=0`, no SGPR/VGPR spills, max VGPR unchanged | [`2026-05-17-hipengine-qwen35-qwen36-w1-unroll600-ablation-diagnostic.json`](results/2026-05-17-hipengine-qwen35-qwen36-w1-unroll600-ablation-diagnostic.json) | 2026-05-17 | W.1 is neutral/noisy; keep current default unroll-600 but remove it from the active optimization queue. Local true legacy path is z-lab Qwen3.5 35B; no z-lab Qwen3.6 35B PARO snapshot was present. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | P1.6 selective prefill-profile `-mcumode`: z-lab legacy + shisa forced-packed 512/128 + 4K/128, max_layers=40 | `HIPENGINE_PREFILL_MCUMODE=1` appends `-mcumode` only to remaining prefill-profile artifacts (`aotriton_wrap`, `qwen35_moe_group_scatter`); dual-use decode/prefill kernels and compact WMMA already use `-mcumode` | `status=diagnostic_rejected`, `performance_claim=false`; P1.6 fixture gate with the knob passed (`max_kl=0.0396`, top-1 `100%`, generated match), generated previews/logits match default across the sweep, tests `27 passed` | two-run medians, prefill-mcumode vs default prefill: z-lab 512 `+0.23%`, z-lab 4K `-0.15%`; shisa packed 512 `+0.55%`, shisa packed 4K `+0.21%`; decode stays within `-0.12%..+0.15%` | tracked peak unchanged: z-lab 512/4K `18.176/20.047 GiB`, shisa 512/4K `18.123/19.995 GiB` | [`2026-05-17-hipengine-qwen35-qwen36-p16-prefill-mcumode-rejected.json`](results/2026-05-17-hipengine-qwen35-qwen36-p16-prefill-mcumode-rejected.json) | 2026-05-17 | Reject as a default build-profile change; keep the env knob only for future compiler diagnostics because the measured surface is neutral/noisy. |
| Qwen3.5-35B-A3B-PARO | w4_paro | P5.3 >1K prefill chunk policy sweep: 512, 1K/1.5K seam, 2K/3K/4K/6K/7K/8K/12K/14K/15K/16K, 17K-24K binary seam, max_layers=40 | Default `PrefillConfig.auto_tune_chunk_sizes=True` now resolves the **actual prompt length**: `<=1024` tokens stays unchunked, `>1024` uses the simple manual-long-equivalent chunks `linear=1024`, `moe=1024`, `full_attn_query=4096`, `full_attn_post=1024`, `full_attn_rope=1024`; manual non-zero chunk sizes still override | `status=diagnostic_retained`, `performance_claim=false`; explicit manual-long fixture gate passed (`max_kl=0.0395689`, top-1 `100%`, generated/expected match); unit tests `27 passed`; post-code smokes show 512 resolves zero chunks and 4K resolves manual-long chunks | manual-long vs prior baseline: 1.5K median `+0.64%`, 2K `+3.01%`, 3K `+5.57%`, 4K `+6.55%`, 8K `+8.46%`, 12K `+9.96%`, 16K `+11.04%`; default 4K/128 smoke after code: `2674.598 tok/s` prefill / `117.367 tok/s` decode | tracked peak stays below the 24 GiB guardrail on retained manual-long rows: 1.5K `18.62 GiB`, 2K `18.80`, 4K `19.51`, 8K `19.62`, 12K `19.74`, 16K `19.85`; linear-only was faster at a few single-pass points (6K/7K/14K) but was not special-cased because it costs more peak memory (up to `+3.27 GiB` vs manual-long at 14K) | [`2026-05-18-hipengine-qwen35-gt1k-prefill-chunk-policy-diagnostic.json`](results/2026-05-18-hipengine-qwen35-gt1k-prefill-chunk-policy-diagnostic.json) | 2026-05-18 | Supersedes the older P5.2 long-only/q8192 autotune row; keep the policy simple and memory-safe: unchunked through 1K, manual-long chunks above 1K. |
| Qwen3.5-35B-A3B-PARO | w4_paro | P3.3 MoE metadata fanout collapse profile gate: 512/128 + 4K/128 + 32K/128 selected-region prefill profile, max_layers=40 | Proposed fused prefix/tile-map/init kernel was **not implemented** because the prerequisite M.3 profile did not show material payoff; current default keeps the explicit `memset -> group_count -> group_prefix -> tile_expert memset -> wmma_tile_map -> scatter_offsets memset -> scatter_gather` sequence | `status=diagnostic_deferred`, `performance_claim=false`; current metadata smoke passes (`prefix_match=True`, `tile_match=True`), group-scatter plan tests pass; source profile is `2026-05-17-hipengine-qwen35-rocprof-amdahl-diagnostic.json` | MoE metadata family share of prefill kernel time: 512 `0.84%`, 4K `0.77%`, 32K `0.57%`; optimistic upper bound for eliminating prefix+tile-map plus two average fill calls: `0.27%`, `0.12%`, `0.09%` of prefill kernel time | neutral/no new buffers | [`2026-05-17-hipengine-qwen35-p33-moe-metadata-fanout-deferred.json`](results/2026-05-17-hipengine-qwen35-p33-moe-metadata-fanout-deferred.json) | 2026-05-17 | Defer/no-op: do not add a diagnostic kernel for a below-noise c=1 prefill opportunity; revisit only if c>N or future scheduler profiling makes metadata multi-percent. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | P3.2 prefill router shared-gate sigmoid fusion: z-lab legacy + shisa forced-packed 512/128 + 4K/128, max_layers=40 | `HIPENGINE_PREFILL_ROUTER_SHARED_GATE_SIGMOID_FUSED=1` routes only tokens>1 legacy-FP16 shared-expert prefill through `qwen35_router_select_sigmoid_shared_kernel`, overwrites the shared-gate column with `sigmoid(logit)` inside router select, and skips `w8a16_shared_gate_sigmoid_fp32`; c=1 decode and packed shared-expert paths keep raw logits | `status=diagnostic_rejected`, `performance_claim=false`; router smoke checks sigmoid logits/select/routing, rocprof confirms `qwen35_router_select_sigmoid_shared_kernel` (`Scratch_Size=0`), Qwen3.5 fixture gate passed (`max_kl=0.0396`, top-1 `100%`, generated match) | two-run medians, fused vs default prefill: z-lab 512 `+0.21%`, z-lab 4K `-0.23%`; shisa packed 512 `+0.66%`, shisa packed 4K `-0.18%` (path intentionally not routed; noise); decode ranges `-0.08%..+0.29%` | tracked peak unchanged: z-lab 512/4K `18.176/20.047 GiB`, shisa 512/4K `18.123/19.995 GiB` | [`2026-05-17-hipengine-qwen35-qwen36-p32-router-sigmoid-rejected.json`](results/2026-05-17-hipengine-qwen35-qwen36-p32-router-sigmoid-rejected.json) | 2026-05-17 | Reject as a default fusion: removing the extra legacy sigmoid launch is correct but not a robust E2E win; keep the env knob as diagnostic-only. |
| Qwen3.5 legacy + Qwen3.6 packed PARO | w4_paro | P3.1 GDN prefill RMSNorm+gate+rotate fusion: z-lab legacy + shisa forced-packed 4K/128 + 32K/128, max_layers=40 | `HIPENGINE_LINEAR_GDN_PREFILL_ROTATE_FUSED=1` uses `qwen35_gdn_prefill_rmsnorm_gate_rotate_fp16` to write `out_rot` directly before the unchanged `awq_fusedw4_prefill_strided_fp16`; fallback remains default | `status=diagnostic_rejected`, `performance_claim=false`; fused kernel smoke bit-exact (`fused_rotate_mismatch=0`), Qwen3.5 fixture gate passed (`max_kl=0.0396`, top-1 `100%`, generated match), generated previews/logits match default across the sweep | two-run medians, fused vs default prefill: z-lab 4K `+0.53%`, z-lab 32K `-0.40%`; shisa packed 4K `+0.52%`, shisa packed 32K `-0.30%`; decode ranges `-0.54%..+0.16%` | tracked peak unchanged: z-lab 4K/32K `20.047/20.320 GiB`, shisa 4K/32K `19.995/20.267 GiB` | [`2026-05-17-hipengine-qwen35-qwen36-p31-gdn-rotate-rejected.json`](results/2026-05-17-hipengine-qwen35-qwen36-p31-gdn-rotate-rejected.json) | 2026-05-17 | Reject as a default fusion: the 4K gain is small, 32K regresses, and memory does not drop because the resident scratch still reserves `recurrent_bf16`. |
| Qwen3.6-35B-A3B-PARO-full4096-e5 unstripped | w4_paro | packed shared-expert decode fusion: 512/128 + 4K/128, max_layers=40 | AOTriton threshold 512 + decode graph replay; packed sidecars only, no W8A16 shadow | `status=diagnostic_retained`, `performance_claim=false`; layout/decode tests `57 passed`; `paro-silu` + `paro-rotate` smoke mismatches 0; no shisa KL/top-1 gate | packed decode `101.717 -> 105.636 tok/s` (+3.9%) at 512 and `103.041 -> 106.777` (+3.6%) at 4K; prefill `2425.637 -> 2451.213` (+1.1%) and `2653.477 -> 2666.743` (+0.5%) | tracked peak unchanged: 512 `18.535 GiB`, 4K `20.406 GiB` | [`2026-05-17-hipengine-qwen36-packed-shared-decode-fusion-diagnostic.json`](results/2026-05-17-hipengine-qwen36-packed-shared-decode-fusion-diagnostic.json) | 2026-05-17 | True packed-W4 optimization recovers about half the forced-legacy decode gap; remaining gap vs legacy is ~`-3.3%/-3.3%` at 512/4K. |
| Qwen3.6-35B-A3B-PARO-full4096-e5 unstripped | w4_paro | forced shared-expert format check: 512/128 + 4K/128, max_layers=40 | AOTriton threshold 512 + decode graph replay; same unstripped shisa checkpoint forced to `packed_paro_w4` vs `legacy_fp16` | `status=diagnostic_retained`, `performance_claim=false`; layout/decode tests `57 passed`; no shisa KL/top-1 gate in this benchmark-only pass | 512/128 packed `2425.637` prefill / `101.717` decode vs legacy `2196.276` / `109.230`; 4K/128 packed `2653.477` / `103.041` vs legacy `2359.452` / `110.412` | tracked peak packed vs legacy: 512 `18.535 -> 18.587 GiB`, 4K `20.406 -> 20.458 GiB` | [`2026-05-17-hipengine-qwen36-shisa-force-legacy-diagnostic.json`](results/2026-05-17-hipengine-qwen36-shisa-force-legacy-diagnostic.json) | 2026-05-17 | Confirms the tradeoff: forced legacy lowers prefill by `-9.5%/-11.1%` but raises decode by `+7.4%/+7.2%` at 512/4K vs packed sidecars. |
| Qwen3.5/Qwen3.6-35B-A3B-PARO | w4_paro | dual shared-expert format check: z-lab legacy 512/128 + 4K/128; shisa unstripped vs stripped-packed 512/128 + 4K/128, max_layers=40 | AOTriton threshold 512 + decode graph replay; z-lab uses restored `legacy_fp16` W8A16 shared expert, shisa unstripped and stripped-packed both use packed sidecars | `status=diagnostic_retained`, `performance_claim=false`; layout/decode tests `55 passed`; no shisa KL/top-1 gate in this benchmark-only pass | z-lab medians: 512/128 `2185.814` prefill / `109.288` decode, 4K/128 `2371.502` / `110.364`; shisa unstripped vs stripped medians: 512/128 `2417.232` / `101.547` vs `2418.130` / `101.634`; 4K/128 `2655.734` / `102.795` vs `2653.591` / `103.057` | tracked peak z-lab 512 `18.587 GiB`, 4K `20.458 GiB`; shisa 512 `18.535 GiB`, 4K `20.406 GiB` for both variants; shisa safetensors size `21.686 -> 19.068 GiB` (-12.1%) | [`2026-05-17-hipengine-qwen35-qwen36-paro-dual-format-diagnostic.json`](results/2026-05-17-hipengine-qwen35-qwen36-paro-dual-format-diagnostic.json) | 2026-05-17 | Original z-lab checkpoint runs again; decode is unchanged vs the prior graph row (512 `-0.05%`, 4K `+0.06%`). Shisa timing deltas are within noise because the unstripped checkpoint already has packed sidecars and the loader prefers them. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1 comparison checkpoint: 512/128, 4K/128, 32K/128, 128K/128, max_layers=40 | baseline AOTriton threshold 512 + decode graph replay; chunked rows use linear/MoE/post/RoPE `1024`, full-attn query `4096` | `status=diagnostic_retained`, Task 26 fixture gates passed, `performance_claim=false`; resident-runner diagnostic now matches the default `LLM.generate()` AOTriton/graph policy, but this historical artifact was captured before the public-API default flip | current/chunked: 512/128 `2216.487` prefill / `109.105` decode; 4K/128 `2504.959` / `110.117`; 32K/128 `1886.344` / `93.923`; 128K/128 `1002.409` / `61.051`; chunked vs unchunked: 4K `+5.7%`, 32K `+8.9%`, 128K `OOM -> 1002.409` | tracked peak 512 `18.581 GiB`, 4K `19.875 GiB`, 32K `20.688 GiB`, 128K `23.656 GiB`; vs nano parent docs: 512 prefill/decode `-13.3%/-5.7%`, 32K `+0.3%/-4.9%`, 128K `+9.7%/-2.5%` | [`chunking`](results/2026-05-16-hipengine-qwen35-prefill-chunking-diagnostic.json), [`comparison tables`](results/2026-05-16-hipengine-qwen35-comparison-tables-diagnostic.json) | 2026-05-16 | Run `python3 scripts/qwen35_compare_tables.py {nano-vllm-amd,llama.cpp-hip,llama.cpp-vulkan,all}` for separate prefill/decode/memory tables; chunking fixes 128K OOM, long-context prefill is at/above parent docs, decode remains slightly behind. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1 long checkpoint: 4K/4K, 32K/128, attempted 128K/128, max_layers=40 | baseline AOTriton threshold 512 + decode graph replay | `status=diagnostic_retained_with_blocker`, inherited threshold-512 fixture gates, `performance_claim=false`; 128K blocked by OOM | 4K/4K prefill `2379.818 tok/s`, decode `108.930 tok/s`; 32K/128 prefill `1718.308 tok/s`, decode `93.933 tok/s`; 128K/128 OOM during prefill scratch reservation | tracked peak 4K/4K `20.53 GiB`, 32K/128 `35.10 GiB`; 128K blocked at `linear_attn.out_rot` allocation | [`2026-05-16-hipengine-qwen35-long-checkpoint-diagnostic.json`](results/2026-05-16-hipengine-qwen35-long-checkpoint-diagnostic.json) | 2026-05-16 | Superseded for 32K/128 and 128K/128 by the chunking checkpoint above; retained as the pre-chunk baseline and 4K/4K context. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1 prompt sweep 32/64/128/256/512/1024/4096 plus 512/128 + 4K/128 graph rows, max_layers=40 | AOTriton threshold sweep | `status=diagnostic_retained`, prefill fixture `max_kl=0.0396`, top-1 `100%`, graph fixture final KL `0`, `performance_claim=false` | Forced AOTriton vs native prefill: 32 `-16.7%`, 64 `-16.6%`, 128 `-10.9%`, 256 `-3.5%`, 512 `+6.4%`, 1024 `+37.6%`, 4096 `+255.7%`; graph rows: 512/128 prefill `2270.750 tok/s`, decode `109.123 tok/s`; 4K/128 prefill `2345.670 tok/s`, decode `110.091 tok/s` | graph rows tracked peak 512 `18.58 GiB`, 4K `20.42 GiB`; AOTriton adds `+0.039/+0.315 GiB` vs native at 512/4K | [`2026-05-16-hipengine-qwen35-aotriton-threshold-sweep-diagnostic.json`](results/2026-05-16-hipengine-qwen35-aotriton-threshold-sweep-diagnostic.json) | 2026-05-16 | Crossover is between 256 and 512 prompt tokens; baseline/default AOTriton policy is `--attn-aotriton-min-tokens 512`. Native attention (`0`) is a diagnostic override only now that the pruned AOTriton runtime is vendored through Git LFS. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1, prompt 512/4096 / decode 128, max_layers=40 | baseline `aotriton_v3_prefill` + decode graph replay | `status=diagnostic_retained`, graph fixture gate `passed=true`, final KL `0`, generated IDs match eager/fixture, `performance_claim=false` | 512/128 prefill `2312.754 tok/s`, decode `109.340 tok/s`; 4K/128 prefill `2372.725 tok/s`, decode `110.303 tok/s` | tracked peak 512 `18.58 GiB`, 4K `20.42 GiB`; sampled HIP used peak 512 `18.60 GiB`, 4K `19.01 GiB` | [`2026-05-16-hipengine-qwen35-decode-graph-replay-diagnostic.json`](results/2026-05-16-hipengine-qwen35-decode-graph-replay-diagnostic.json) | 2026-05-16 | One-step HIP graph replay closes the opt-in AOTriton decode gap to parent from roughly -12%/-10% to -5.8%/-2.4%; threshold policy is now covered by the sweep artifact above. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1, prompt 512/4096 / decode 128, max_layers=40 | opt-in `aotriton_v3_prefill_gate_rotate` | `status=diagnostic_retained`, fixture `max_kl=0.0396`, top-1 `100%`, generated IDs match, `performance_claim=false` | 512/128 prefill `2312.857 tok/s`, decode `101.703 tok/s`; 4K/128 prefill `2371.534 tok/s`, decode `102.211 tok/s` | tracked peak 512 `18.58 GiB`, 4K `20.42 GiB`; sampled HIP used peak 512 `18.60 GiB`, 4K `19.01 GiB` | [`2026-05-16-hipengine-qwen35-aotriton-gate-rotate-diagnostic.json`](results/2026-05-16-hipengine-qwen35-aotriton-gate-rotate-diagnostic.json) | 2026-05-16 | AOTriton threshold 512 is now the default (`attn_aotriton_min_tokens=512`); native attention (`0`) is diagnostic only. Gate is fused into PARO rotate and BF16 attention output aliases the old gated scratch, saving memory while throughput is neutral/slightly negative. |
| synthetic GEMV fixture | gguf_q4_k | rows=1 K/N 512/128 + 4096/128 | lossless pack8 repack vs raw GGUF/PARO/BF16 | `status=diagnostic_retained`, synthetic pack8 smoke max abs `0`, real Qwen3.5 Q4_K_M tensor pack8 vs raw CPU max abs `0`, GPU vs CPU max abs `1.79e-07`, `performance_claim=false` | 512/128 pack8 `3.033 us` vs raw `3.494`, PARO `3.814`, dense `3.325`; 4096/128 pack8 `4.262 us` vs raw `9.490`, PARO `6.654`, dense `3.434` | n/a | [`2026-05-16-hipengine-gguf-q4k-pack8-gemv-diagnostic.json`](results/2026-05-16-hipengine-gguf-q4k-pack8-gemv-diagnostic.json) | 2026-05-16 | Kernel microbench only, not an `LLM.generate()` throughput row; pack8 stores FP32 scale/min terms and emits FP32 output. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m / gguf_q8_0 / gguf_q4_1 / gguf_ud_q4_k_xl | local quant E2E coverage | Q8_0 keeps raw native GGUF materialization and adds Q8_0 embedding lookup; Q4_1/F16/IQ4_XS materialize as explicit dense-BF16 fallback records and use registered BF16 dense GEMV; public generator keys registered for all four local quant names | `status=diagnostic_retained`, `performance_claim=false`; all four `LLM.generate()` fixtures pass repeat=2 with no torch import. Q4_K_M IDs `[220,16,13,271]`; Q8_0/Q4_1/UD-Q4_K_XL IDs `[220,16,13,198]`; targeted materialization/embedding/dispatch tests `32 passed` | E2E wall times diagnostic only: Q4_K_M `0:23.71`, Q8_0 `0:04.29`, Q4_1 `0:09.77`, UD-Q4_K_XL `0:14.57` | n/a | [`2026-05-17-hipengine-gguf-local-quant-coverage-diagnostic.json`](results/2026-05-17-hipengine-gguf-local-quant-coverage-diagnostic.json) | 2026-05-17 | Correctness coverage only; dense-BF16 fallback is not a throughput path, and public full-model prefill is still token-serial. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | fixture prompt decode graph replay + GPU sampling | public `LLM.generate()` uses resident prefill, then `capture_decode_graph(..., steps_per_replay=1)` for remaining greedy decode tokens; graph consumes device lm-head argmax token IDs, advances device position/context, records generated IDs on device, and runs GGUF Q6_K lm-head + `argmax_f32` on GPU | `status=diagnostic_retained`, `performance_claim=false`; graph/eager IDs `[220,16,13,271]` match fixture; final logits finite with top-1 `271`, `max_abs=0.0`, KL `0.0`; public E2E repeat=2 remains exact; rocprof shows runtime-state advance/record kernels and resident KV append/decode counts | graph smoke: capture `0.0717 s` excluded from replay decode `0.0225 s` for 3 graph replays; diagnostic only | n/a | [`2026-05-17-hipengine-gguf-decode-graph-replay-diagnostic.json`](results/2026-05-17-hipengine-gguf-decode-graph-replay-diagnostic.json) | 2026-05-17 | Public decode graph wiring only: full-model prefill is still token-serial; no throughput row promoted. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | rows>1 prefill projection surfaces | `launch_gguf_linear(..., rows>1)` routes to Q4_K pack8 `pack8_prefill_*` and raw Q8_0/Q5_K/Q6_K `prefill_*` variants with BF16/FP16/F32 output surfaces; row-grid measured-equivalent kernels keep exact GGML quant math | `status=diagnostic_retained`, `performance_claim=false`; rows=4 projection smoke worst max abs `0.0`; E2E repeat=2 remains exact; rocprof microbench shows all Q4_K pack8 and raw Q8_0/Q5_K/Q6_K prefill kernels, and Qwen layer-3 profile shows six Q4_K pack8 prefill launches with `Grid_Size_Y=4` plus `attn_fwd` | synthetic rows=4 durations: Q4 pack8 BF16→F32/FP16/BF16 `6.24/6.28/6.48 us`, Q8_0 `3.44/2.92/2.88 us`, Q5_K `5.48/4.76/4.72 us`, Q6_K `4.88/4.60/4.28 us`; diagnostic only | n/a | [`2026-05-17-hipengine-gguf-prefill-projection-diagnostic.json`](results/2026-05-17-hipengine-gguf-prefill-projection-diagnostic.json) | 2026-05-17 | Layer-level projection wiring only: public full-model prefill is still token-serial until linear-attention bulk scheduler lands; no throughput row promoted. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | layer-3 full-attention prefill threshold/AOTriton V3 | `run_full_attention_prefill_layer(...)` uses `PrefillConfig.attn_aotriton_min_tokens` style selection; below threshold uses native sequential fallback, eligible rows use GGUF Q/K/V projection + multi-position q/k RMSNorm+RoPE + BF16 prompt KV append + AOTriton V3 compact-varlen + BF16 gate | `status=diagnostic_retained`, `performance_claim=false`; threshold sweep selects native for rows 1/2 and AOTriton for rows 4 at threshold 3; final-row CPU-bridge oracle passes hidden tolerance/top-1/KL; E2E repeat=2 remains exact; rocprof shows `attn_fwd` | sweep rows 1/2 native, row 4 AOTriton; row-4 layer probe `0.0446 s` diagnostic only | n/a | [`2026-05-17-hipengine-gguf-aotriton-v3-prefill-diagnostic.json`](results/2026-05-17-hipengine-gguf-aotriton-v3-prefill-diagnostic.json) | 2026-05-17 | Historical layer-level AOTriton wiring; superseded by rows>1 projection variant evidence above for the projection blocker. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | fixture prompt resident decode + GPU full-attention prelude | public `LLM.generate()` uses resident `prefill()`/`step()`; full-attention q/gate split, BF16->FP32 K cast, F32-weight q/k RMSNorm+RoPE, KV append, softmax, and gate now run on GPU with `KVLiveSpans` | `status=diagnostic_retained`, `performance_claim=false`; layer CPU-bridge oracle passes hidden tolerance/top-1/KL gate; E2E repeat=2 passes expected text/IDs and no `torch` import; rocprof confirms expected kernels | prompt prefill `14.65 tok/s`; resident decode steps `15.75/15.57/15.85 tok/s`; historical resident CPU-bridge row was `16.59/16.71/16.77 tok/s` and old full replay was `5.58 -> 2.82 tok/s` | tracked peak `0.561 GiB`; allocations return to zero after close | [`2026-05-17-hipengine-gguf-full-attn-gpu-prelude-diagnostic.json`](results/2026-05-17-hipengine-gguf-full-attn-gpu-prelude-diagnostic.json) | 2026-05-17 | Historical diagnostic: removes host full-attention bridge copies, but predates AOTriton layer prefill above. |
| Qwen3.5-0.8B GGUF | gguf_q4_k_m | fixture prompt resident decode | public `LLM.generate()` now uses resident `prefill()`/`step()` instead of `sample_next_token(context_ids)` full replay | `status=diagnostic_retained`, `performance_claim=false`; E2E repeat=2 passes expected text/IDs and no `torch` import | prompt prefill `15.76 tok/s`; resident decode steps `16.59/16.71/16.77 tok/s` vs old full-replay context trend `5.58 -> 2.82 tok/s` | tracked peak `0.558 GiB`; allocations return to zero after close | [`2026-05-17-hipengine-gguf-resident-session-diagnostic.json`](results/2026-05-17-hipengine-gguf-resident-session-diagnostic.json) | 2026-05-17 | Historical diagnostic: still used CPU-hosted full-attention bridge; superseded by GPU-full-attn diagnostic above. |
| Qwen3.5-0.8B GGUF vs Qwen3.5-35B PARO | GGUF Q4_K_M vs w4_paro | GGUF fixture prompt + retained PARO 512/128/4K diagnostics | cross-model diagnostic comparison | `status=diagnostic_retained`, `performance_claim=false`; GGUF E2E fixture passes, PARO rows sourced from existing accepted/diagnostic artifacts | GGUF prefill `15.71 tok/s`, decode step1 `5.58 tok/s` → step4 `2.82 tok/s`; PARO native fixture prefill `46.96 tok/s`, decode `101.61 tok/s`; PARO AOTriton 512/128 prefill `2183.26 tok/s`, decode `101.46 tok/s`; parent target prefill `2682.66 tok/s`, decode `116.26 tok/s` | GGUF resident estimate `0.355 GiB`; GGUF file `0.496 GiB`; hipENGINE PARO owned `1.514 GiB`; parent PARO peak `18.797 GiB` | [`2026-05-16-hipengine-gguf-vs-paro-diagnostic.json`](results/2026-05-16-hipengine-gguf-vs-paro-diagnostic.json) | 2026-05-16 | Historical pre-resident diagnostic; not apples-to-apples: GGUF is 0.8B and correctness-first with CPU full-attention bridge, PARO rows are 35B retained artifacts. No throughput row promoted. |
| synthetic GEMV fixture | gguf_q4_k | rows=1 K/N 512/128 + 4096/128 | lossless pack8 BF16 output vs FP32 output plus cast | `status=diagnostic_retained`, synthetic pack8 BF16-output smoke bit mismatch `0`, real Qwen3.5 Q4_K_M tensor BF16-output smoke max abs `1.22e-04` with `1/2048` bit mismatch, `performance_claim=false` | 512/128 BF16 out `3.033 us` vs FP32+cast `5.821 us`; 4096/128 BF16 out `4.400 us` vs FP32+cast `7.046 us` | n/a | [`2026-05-16-hipengine-gguf-q4k-pack8-bf16out-diagnostic.json`](results/2026-05-16-hipengine-gguf-q4k-pack8-bf16out-diagnostic.json) | 2026-05-16 | Kernel microbench only; direct BF16 output is about equal to FP32 output alone but avoids a separate cast kernel. |
| synthetic GEMV fixture | gguf_q4_k | rows=1 K/N 512/128 + 4096/128 | lossless pack8 repack vs raw GGUF/PARO/BF16 | `status=diagnostic_retained`, synthetic pack8 smoke max abs `0`, real Qwen3.5 Q4_K_M tensor pack8 vs raw CPU max abs `0`, GPU vs CPU max abs `1.79e-07`, `performance_claim=false` | 512/128 pack8 `3.033 us` vs raw `3.494`, PARO `3.814`, dense `3.325`; 4096/128 pack8 `4.262 us` vs raw `9.490`, PARO `6.654`, dense `3.434` | n/a | [`2026-05-16-hipengine-gguf-q4k-pack8-gemv-diagnostic.json`](results/2026-05-16-hipengine-gguf-q4k-pack8-gemv-diagnostic.json) | 2026-05-16 | Kernel microbench only, not an `LLM.generate()` throughput row; pack8 stores FP32 scale/min terms and originally emitted FP32 output. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1, prompt 512/4096 / decode 128, max_layers=40 | `native_prefill_c1_multiloop` | `status=diagnostic_retained`, fixture `max_kl=0.0341`, top-1 `100%`, dual fused-W4 trace confirms launch, `performance_claim=false` | 512/128 prefill median `2077.262 tok/s`, decode `~101.2 tok/s`; 4K/128 prefill median `659.950 tok/s`, decode `102.146 tok/s` | fixture owned device `1.51 GiB` diagnostic accounting | [`2026-05-15-hipengine-qwen35-native-prefill-multiloop-512-4k-diagnostic.json`](results/2026-05-15-hipengine-qwen35-native-prefill-multiloop-512-4k-diagnostic.json) | 2026-05-16 | Active multiloop retained diagnostic after fusing paired transposed W4 prefill projections into one dual fused-W4 launch; not an accepted `LLM.generate()` throughput row and still below parent target. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=8, prompt 8 first compact slab | `native_prefill_compact_cN_plan` | `status=blocked`, slab metadata valid, `performance_claim=false` | no packed prefill launched; metadata only | n/a | [`2026-05-15-hipengine-qwen35-native-prefill-compact-c8-blocked.json`](results/2026-05-15-hipengine-qwen35-native-prefill-compact-c8-blocked.json) | 2026-05-15 | Historical plan-only blocker, superseded by native compact prefill correctness artifacts above. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1, prompt 512 / decode 32, max_layers=40 | `single_request_native_full` | `status=accepted`, `max_kl=0.0168`, `top1=100%`, `performance_claim=false` | fixture native prefill 45.72 tok/s; repeated-token bench prefill 46.96 tok/s, decode 101.61 tok/s | owned device 1.51 GiB (diagnostic accounting) | [`2026-05-15-hipengine-qwen35-native-prefill-full-single-request-accepted.json`](results/2026-05-15-hipengine-qwen35-native-prefill-full-single-request-accepted.json) | 2026-05-15 | Correctness accepted, but slower than serial c=1 fixture prefill 117.24 tok/s and parent 2682.66 tok/s; no throughput row promoted. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=1, prompt 8 / decode 1, max_layers=40 | `scheduler_serial_slot_bridge` | `status=blocked`, `finite_logits=true`, `performance_claim=false` | prefill 90.464 tok/s; aggregate decode 106.765 tok/s; per-request decode 106.765 tok/s | peak allocator n/a; max batch 1, max sequence 10 | [`2026-05-15-hipengine-qwen35-c1-scheduler-serial-bench-blocked.json`](results/2026-05-15-hipengine-qwen35-c1-scheduler-serial-bench-blocked.json) | 2026-05-15 | Reduced diagnostic shape and serial row execution; not the c=N 512/128 retained protocol. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=2, prompt 8 / decode 1, max_layers=40 | `scheduler_serial_slot_bridge` | `status=blocked`, `finite_logits=true`, `performance_claim=false` | prefill 103.567 tok/s; aggregate decode 107.149 tok/s; per-request decode 53.575 tok/s | peak allocator n/a; max batch 2, max sequence 10 | [`2026-05-15-hipengine-qwen35-c2-scheduler-serial-bench-blocked.json`](results/2026-05-15-hipengine-qwen35-c2-scheduler-serial-bench-blocked.json) | 2026-05-15 | `batch_execution.throughput_claim_eligible=false`; native compact/c-aware c>N kernels remain Task #15. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=4, prompt 8 / decode 1, max_layers=40 | `scheduler_serial_slot_bridge` | `status=blocked`, `finite_logits=true`, `performance_claim=false` | prefill 111.226 tok/s; aggregate decode 108.434 tok/s; per-request decode 27.108 tok/s | peak allocator n/a; max batch 4, max sequence 10 | [`2026-05-15-hipengine-qwen35-c4-scheduler-serial-bench-blocked.json`](results/2026-05-15-hipengine-qwen35-c4-scheduler-serial-bench-blocked.json) | 2026-05-15 | Aggregate decode stays flat because rows execute serially; do not compare as throughput win. |
| Qwen3.5-35B-A3B-PARO | w4_paro | c=8, prompt 8 / decode 1, max_layers=40 | `scheduler_serial_slot_bridge` | `status=blocked`, `finite_logits=true`, `performance_claim=false` | prefill 115.080 tok/s; aggregate decode 108.904 tok/s; per-request decode 13.613 tok/s | peak allocator n/a; max batch 8, max sequence 10 | [`2026-05-15-hipengine-qwen35-c8-scheduler-serial-bench-blocked.json`](results/2026-05-15-hipengine-qwen35-c8-scheduler-serial-bench-blocked.json) | 2026-05-15 | Confirms serial bridge blocker: per-request decode falls with c while aggregate stays ~109 tok/s. |

## Table conventions

- Workload format is `prompt_tokens/decode_tokens` unless otherwise stated.
- `Peak GiB` means peak allocated/reserved as emitted by the benchmark; note the
  exact field in the linked artifact when ambiguous.
- `Validation` summarizes correctness quality gates; detailed KL/top-1 or
  fixture results belong in the JSON artifact.
- For parent/source-lineage rows, use the parent doc path as `Source` and keep
  them clearly separated from hipEngine measurements.

## UD raw IQ2-XS residency diagnostic

The September 7 zbook K_S raw-IQ2_XS candidate measured counted weight buffers
of 21,125,912,576 versus 20,973,418,496 bytes (-0.72%), 162/162 baseline top-1
matches and maximum baseline-relative KL 0.000923. Three fresh-process
captures recorded byte-identical logits and forced tokens. Against the
tokenwise teacher it matched 162/162 choices with maximum KL 0.003912.
This was a default-off diagnostic, not current production evidence.
Its command references `/tmp/ud-iq2-xs-suite.py`, which was not committed;
the experiment cannot be reproduced solely from this repository.
[Original artifact](results/2026-09-07-zbook-ud-iq2-xs-diagnostic.json).

## Moved from the compact scoreboard (2026-09-13)

`benchmarks/README.md` is the compact current-row scoreboard; this section holds
the material that was in it and is not a current row: the Qwen4Exp / Framework
gfx1151 optimization journal, the Qwen3.8-Flash-Next implementation-first
status, the long-form topline campaign narrative, the Surya planner/kernel
internals, the harness catalog (a duplicate of `benchmarks/HARNESSES.md`), and
the per-campaign delta prose from sections that stayed. Text is verbatim,
grouped by the section it came from; artifact links resolve from this directory
exactly as they did there. Nothing was dropped: every non-blank line of the
former scoreboard is present in one of the two files.

<!-- moved from benchmarks/README.md: # hipEngine Topline Benchmarks -->
Surya OCR 2 tiles both of its attention score matrices by query rows, so the
live score scratch is bounded by a budget rather than quadratic in the
sequence. A 300-DPI A4 page (220x156 patch grid, 34320 patches) needs a 527 MB
vision score tile instead of the 56.5 GB a dense score matrix would require,
and the checkpoint's 16.7 MP preprocessor ceiling (256x256, 65536 patches)
1.01 GB instead of 206 GB. Each tile still attends over the full key range, so
the result is the dense full-image attention result: under a 12 MiB budget
(4-10 tiles per page, partial tiles included) the tiled and dense paths are
bit-identical over 4562 teacher-forced full-vocabulary rows — mean/p95/p99/max
KL `0.000e+00`, top-1 `100%` — and the lane reproduces the torch fp32 reference
ids exactly on six of the seven acceptance pages. The text prefill uses the
same query-row tiling and the same planner, so its causal scores are 70 MB
rather than 2.36 GB for the page's 8580 image tokens and 268 MB rather than
8.59 GB at a full 16384-token prompt; the measured prefill peak falls 7.03 ->
4.75 GB for the page and 14.71 -> 6.39 GB at a full prompt for 0.7% and 3.1%
wall-clock, and the tiled logits are bit-identical to the dense path. The
generator's default text context is 16384 tokens, set with
`LLM(max_sequence_length=...)`: 403 MB of the 3087 MB resident, at 24.58 KiB per
context token, which fits a 300-DPI A4 page's 8580 image tokens with room for a
full-page output. The value is measured against both bounds rather than
assumed: 12288 (upstream Surya's own per-slot budget) cannot serve the A4 row's
declared 4000-token output at all, while at the A4's measured output a
16384-token context reaches 14.49 MP against the 120 s vision budget's 14.56 MP
ceiling, and 32768 would cost 403 MB more resident plus 4% more decode time per
token for pages that exceed the vision budget anyway. The two score tiles are
`LLM(vision_max_scratch_bytes=...)` and `LLM(prefill_max_scratch_bytes=...)`.
[Attention memory](results/2026-09-12-gfx1151-surya-attention-memory.json),
[context default](results/2026-09-13-gfx1151-surya-context-default.json),
[text-prefill tiling](results/2026-09-13-gfx1151-surya-text-prefill-tiling.json),
[numerical gate](results/2026-09-12-gfx1151-surya-numerical-gate.json),
[vision tiling cost](results/2026-09-13-gfx1151-surya-vision-tiling-cost.json).

The budget bounds the tile, but it is not the shape rule. The widest tile that
fits is a bad shape wherever the dense score matrix is small: at 1024 patches
the 512 MiB budget admits the whole dense matrix (193.54 ms) where a 128-row
tile runs 135.52 ms (1.428x), and at 4096 patches it admits 2730 rows
(1123.42 ms) where 128 rows runs 874.38 ms (1.285x). The block is therefore
capped at `max(128, ceil(rows / 32))` rows — 128 for every grid up to 4096
patches, growing with the grid above that — so the budget stays the binding
constraint at page scale, where a wider tile is what the page wants. The width
is then rounded down to a whole number of 32-lane wavefronts, which is the line
the page-scale curve actually separates on: on the A4 page, across the two
retained sweeps, every measured width that is a multiple of 32 runs
43318-44831 ms and every width that is not runs 46168-48496 ms, so every
non-multiple is slower than every multiple in its own sweep and the means differ
by 7.2%. The 512 MiB budget derives 325 rows, on the slow side of that line, so
rounding down to 320 rows takes **47836.19 -> 43318.30 ms (1.104x)** while
shrinking the tile 510.6 -> 502.7 MiB. On the A4 grid the budget, not the cap, is what stops
the page: the cap admits 1073 rows there and the page's time optimum is a
plateau at 2048-8192 rows, so the default sits **7.4% above the optimum** for
1/12.8th of its scratch (502.7 MiB against 6435.0 MiB) and the curve is past its
knee — same-run 320 rows 43288 ms, 1024 41711, 2048 40618, 3072 40362, 4096
40076 ms, with the marginal return falling from 5.60 ms/MiB at 256 -> 320 to
1.43, 0.68 and 0.16, then a 0.93% turn-up at 8192 rows. The envelope is not
optimal at every grid, and the misses are reported rather than hidden: at 6400
patches a 96-row tile is 1940.93 ms against the 2130.11 ms the cap picks (10%).
The shape curve is also not monotone, and the rounding is a tie-break rather
than a guarantee: an earlier A4 sweep recorded a 400-row tile at 45050 ms, only
1.1% off the slowest multiple that sweep measured (352 rows, 44568 ms), and at
4096 patches 192/256/341/512/1024 rows are 24-89% slower than 128, with 512 — a
multiple of 32 — the slowest shape measured there (1667 ms against 881 ms), so a
wider tile is not automatically safe. Where those spikes fall has no measured explanation
yet. Measured with `python3
scripts/surya_vision_tiling_cost.py --reps 7` for the 256-6400-patch grids and
`--reps 2 --passes 2` for the A4 grid, one runner per shape, one discarded
warm-up, median wall clock around `vision_forward` only; a second two-pass sweep
on a quiet GPU reproduces the first to a median 0.31% over all 67 rows, and the
A4 rows agree between their two passes within `max(10%, 2 ms)`.
[Old vs new default in one run](results/2026-09-13-gfx1151-surya-tile-shape-ab.json),
[vision tiling cost](results/2026-09-13-gfx1151-surya-vision-tiling-cost.json),
[vision tiling cost, two-pass re-check](results/2026-09-13-gfx1151-surya-vision-tiling-cost-v2.json),
[A4 page shapes](results/2026-09-13-gfx1151-surya-vision-tiling-a4.json),
[A4 page shapes, two-pass](results/2026-09-13-gfx1151-surya-vision-tiling-a4-v2.json),
[A4 time/memory curve](results/2026-09-13-gfx1151-surya-vision-tiling-a4-curve.json),
[A4 launch ceiling](results/2026-09-13-gfx1151-surya-vision-tiling-a4-ceiling.json).

Surya's KV write and decode read the same `KVLiveSpans` `(base_offsets,
live_counts, token_positions, evict_mask)` metadata the rest of the engine uses,
over the head-major fp32 planes the prefill path already addresses.
`surya_scatter_kv_f32_spans` resolves each logical token index through the page
table and skips slots that are outside `live_counts`, empty, or evicted;
`surya_full_attn_decode_f32_spans` fuses the decode chain (batched-SGEMM QK^T,
scale, row softmax, batched-SGEMM AV) into one GQA-fused split-K producer plus a
reduce. One producer block per `(kv_head, context chunk)` computes all four
query heads of that KV head from a single K/V read, so each plane is read once
per KV head instead of once per query head, and no `(nq, max_seq)` score row is
materialized; split-K is what makes that possible at Surya's geometry, since a
`capacity`-sized LDS score row would need 66560 B at the 16384-token default
against a 64 KiB workgroup limit. On gfx1151, fp32, one query row, the fused
route is 2.3-9.5x the rocBLAS parent across context lengths 128-16384 (0.28 ->
0.12 ms/token at 128, 1.98 -> 0.30 at 2048, 8.63 -> 0.91 at 8580, 16.93 -> 2.06
at 16384, six full-attention layers per token), with the dense-fill output
agreeing to 3.3e-07 absolute. The ratio is monotone from 512 tokens up; below
that both routes are tens of microseconds and the parent's own per-layer time
swings enough that the sub-512 ratios move by ~0.5x between runs. The split plan targets a constant split count
rather than a constant chunk, because the producer's parallelism is
`num_kv_heads * num_splits`: at 2048 tokens a 1024-token chunk (4 blocks) ran at
0.96x the parent while a 32-token chunk (128 blocks) ran at 6.2x, and at 16384
tokens a 256-token chunk (128 blocks) beat a 32-token one (1024 blocks) because
the reduce then has 512 partials per head. Across the 12-page lane suite every
case improves, decode median 53.9 -> 55.4 tok/s (+2.1% to +6.8%, 55.35 -> 56.64
on the retained `small` workload) with vision and prefill flat within noise, all
24 rows PASS on full-sequence oracle equality with empty `gate_failures`.
[Isolated decode attention](results/2026-09-13-gfx1151-surya-kv-spans-decode-attention.json),
[lane suite](results/2026-09-13-gfx1151-surya-kv-spans-decode.json).



Non-GR linear structural floor measured on Framework gfx1151:
the GDN-gate (2560,6144) exact coltile is 1.94x/1.86x slower than the
3-plane MMQ chain, but 91.2% of F32 outputs differ and the MMQ error is
only ~2x the parent's own f32-order deviation from float64 truth, so no
plane count or repair can lift the failed T2 bars. The linear family is
at its structural floor under the current numerics policy.
[Discriminator](results/2026-09-07-framework-qwen4exp-gate-mmq-discriminator.json).

Exact iu8-risk+repair MoE gate/up PROMOTED on Framework gfx1151:
clean full12-case chunk1024 A/B preserves all 72 trajectories exactly and
improves every prefill case; PP512/1024/4096 +7.602%/+8.842%/+8.361%,
per-case prefill +7.54% to +9.06%, total request 0.95674x. Production binds
HIPENGINE_QWEN4_EXP_Q4_IU8_EXACT=1 (strict 0), risk multiplier default 4.
[Production](results/2026-09-07-framework-qwen4exp-q4-iu8-exact-production.json)
[State](results/2026-09-07-framework-qwen4exp-q4-iu8-exact-state.json)
[Screen](results/2026-09-07-framework-qwen4exp-q4-iu8-exact-screen.json)
[Flip probe](results/2026-09-07-framework-qwen4exp-q4-iu8-flip-probe.json).

Exact iu8-risk+repair MoE gate/up admitted default-off on Framework gfx1151:
five-case off/on/off state gate at chunk1024 is bit-identical to the
production pair2 route (full logits, decode steps, state, full KV);
actual-weight screens span 32 cases at 1.50-2.00x with the risk
criterion multiplier floor between 0.5 and 1 (default 4).
Canonical 12-case A/B pending.
[State](results/2026-09-07-framework-qwen4exp-q4-iu8-exact-state.json)
[Screen](results/2026-09-07-framework-qwen4exp-q4-iu8-exact-screen.json).

Exact iu8-risk+repair MoE gate/up candidate retained (kernel-only):
actual-weight screens on layers 0/3/10/26 are bit-identical to the exact
pair2 parent in all 32 cases at multiplier 1-8, with 1.50-2.00x
operation-complete speedups; the multiplier floor (below which flips
escape) is between 0.5 and 1. No runtime route or default changed yet.
[Screen](results/2026-09-07-framework-qwen4exp-q4-iu8-exact-screen.json)
[Flip probe](results/2026-09-07-framework-qwen4exp-q4-iu8-flip-probe.json).

Expanded F32 Q8 cache rejected on Framework gfx1151:
UD-Q4_K_XL actual attention-gate1024 projection11.079->69.026ms
(+523.0%),60MiB extra weight storage/~14.8ms setup;80 exact
gate/shared-down pairs. Candidate removed,production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-q8-f32-cache-rejected.json).

Q8 early wave publication rejected on Framework gfx1151:
UD-Q4_K_XL actual attention-gate512/1024 projection5.200->5.953ms
and11.019->12.114ms (+14.5%/+9.94%);all80 gate/shared-down pairs exact.
VGPR72->64 did not pay;candidate removed,production rates unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-q8-early-publication-rejected.json).

Post-four-head QSA family refresh at clean `30b92de13`,Framework gfx1151,
UD-Q4_K_XL/BF16 KV/chunk1024:four-category p4096 device sum
21.227->20.305s (-4.345% snapshot),QSA2.068->1.331s (-35.66%).
FFN10.214s/non-GR linear4.452s remain largest targets. Twelve phases
fully attributed;earlier Vulkan profiles reused,not a causal A/B or new
throughput comparison.
[Evidence](results/2026-09-07-framework-qwen4exp-post-qsa-quad-family.json).

Four-head QSA promoted:p4096 PP185.413->192.034 (+3.571%),
TG13.990->13.496 (-3.531%),all4 long-request means improve1.010-1.016x.
72 trajectories exact;transition cost included,short paths unchanged.
Staged protocol/variance explicit;not a CPU-recovery fix.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-head-quad-production.json).

Four-head QSA admission:six full-logit/state/KV cases exact,all4 p4096
categories,24 sparse calls each,zero dense/decode calls. Default-off
quad mode;full-request timing including CPU recovery still pending.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-head-quad-state.json).

Four-head QSA leaf candidate:1.033x/1.063x versus two-head candidate at
512/1024 rows,20 exact pairs,23 tests. VGPR72->112,no scratch/LDS.
No runtime/default or whole-request change.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-head-quad.json).

Advancing GDN full-layer graphs:code/mixed4096 tokens/state exact across
all36 captured layers. Warm16-step graph~1.049s versus eager~1.046-1.047s,
setup228-232ms charged in first graph arm. No warm AR speedup established;
production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-gdn-advancing-graph.json).

GDN paired layer-graph candidate:layers0/24/46 restored-state medians
1.405->1.021ms /1.464->1.034ms /1.534->1.098ms,60 pairs exact.
Setup8.4-9.3ms/layer;production MoE baseline engaged. Not full-step AR
or a production speedup.
[Evidence](results/2026-09-07-framework-qwen4exp-gdn-layer-graph-paired.json).

GDN layer-graph feasibility:layer0 after p4096,production MoE cache
baseline verified1 capture/19 replays,exact state/output. Exploratory
0.938->0.904ms medians;not counterbalanced/full-step/setup-inclusive.
No production change.
[Evidence](results/2026-09-07-framework-qwen4exp-gdn-layer-graph-current.json).

CPU-active transition workaround rejected:100ms activity reduces
decode-only8.948->8.861s,but charged total is8.961s and request
29.922->29.939s. Exact state;no production warm-up or policy change.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-active-transition.json).

QSA CPU-floor diagnostic:policy17 minimum2->4GHz accepted but early
decode1.169/1.589s and~1.5GHz/~600MHz feedback persist. Original
minimum/affinity restored;no production policy change.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-cpu-floor.json).

ROCr MWAITX-request diagnostic:parent/candidate tg128 wall8.496/8.937s,
early CPU-frequency split persists. Exact state;runtime hashes retained,
actual MWAITX engagement unproven. No production environment change.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-mwaitx.json).

HIP wait-policy QSA probe:spin was already1;yield1->2 accepted but early
CPU recovery penalty persists. Parent/candidate tg128 wall8.496/8.925s
(spin),8.509/8.940s (yield),exact state. No production flag change.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-wait-policy.json).

CPU17 affinity isolation does not fix QSA transition:parent/candidate
early decode1.167/1.573s,exact state,early~1.5GHz/~600MHz.
Original affinity restored;no production pinning or clock changes.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-phase-affinity.json).

QSA transition frequency sampling:after candidate prefill,early decode
remains near600MHz versus parent~1.5GHz;both later~5.1GHz.
Wall1.170->1.567s,sampling3.5-8ms. No clock changes;policy/firmware
trigger still unproven and candidate remains default-off.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-phase-frequency.json).

QSA CPU-counter isolation:early decode wall1.169->1.581s despite
~3.91B instructions and1.72-1.75B cycles in both arms,100% counter
running. Lower effective CPU rate is plausible;clock cause unproven.
No production change.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-phase-perf.json).

QSA transition CPU accounting:early decode wall1.170->1.574s follows
thread CPU1.165->1.563s;no GC or major faults. Off-CPU waiting does
not explain this run. Instructions/cycles next;production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-phase-cpu.json).

QSA early-transition trace:same29440 kernels,parent/candidate GPU
busy981.8/976.1ms but wall1203.1/1569.3ms. Extra time is outside
kernel execution;CPU/submission investigation next. Profiler changes
queue ring;no production or throughput claim.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-phase-trace.json).

QSA phase isolation:decode flag held0,preceding candidate prefill changes
code/mixed tg128 wall8.478->8.925s /8.482->8.936s,exact tokens/state.
Extra~0.45s concentrates in first16 steps;steady tail converges.
Candidate remains default-off;hardware cause not established.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-prefill-phase.json).

Paired-head flag-only decode isolation:fixed parent roots,code/mixed4096,
4 balanced pairs of16 steps,wall+0.055%/+0.019%,exact tokens/state,
zero paired-head calls. Does not explain candidate-prefill phase effects;
production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-decode-flag.json).

Paired-head QSA staged model run:p4096 PP186.922->193.577 (+3.560%),
TG13.662->12.771 (-6.526%);72 exact,first24 samples preserved.
Two long-request means regress;candidate retained default-off pending
decode/phase investigation. No production change.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-head-pair-model.json).

Paired-head QSA admission:eight full-logit/state/KV cases exact,
all four p4096 categories,24 sparse calls each,zero decode/short calls.
Both binders0;no production change,staged throughput gate pending.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-head-pair-state.json).

H256 QSA paired-head kernel candidate:synthetic2051-selected attention
512/1024 rows2.544x/2.610x,30 pairs exact,23 tests. VGPR40->72,
no scratch/LDS. No runtime/default change or whole-model speedup claim.
[Evidence](results/2026-09-07-framework-qwen4exp-qsa-head-pair.json).

Raw-vector square64 rejected against production128x64:actual Q512/1024
screen0.959-0.985x,80 exact pairs,27 tests. Candidate removed,
production unchanged;historical zbook evidence remains separate.
[Evidence](results/2026-09-07-framework-qwen4exp-mmq-square64-rejected.json).

Prepacked MMQ token64 rejected:qkv/SSM512/1024 screen0.931-0.969x,
80 exact pairs,27 tests. Lower VGPR did not improve timing.
Prepacked128 and promoted raw-Q64 defaults unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-prepacked-token64-rejected.json).

Raw-Q token64 promoted:full12-case PP190.315->191.353 (+0.545%)/
202.324->203.168 (+0.417%)/186.490->186.895 (+0.217%),72 exact.
All PP and11 request means improve;Japanese4096 request loss0.183%
explicitly retained under prefill-first policy. External rates unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-mmq-token64-production.json).

Raw-Q token64 admission:five chunk1024 full-logit/state/KV cases exact,
12/48 calls,zero decode/final owners. Prepacked/GR unchanged,both
binders0;no production change,throughput gate pending.
[Evidence](results/2026-09-07-framework-qwen4exp-mmq-token64-state.json).

Raw MMQ token64 candidate:large Q1024 layer3/7 operation-complete
screens1.109x/1.138x,200 pairs exact,23 tests. VGPR184->160,no scratch.
Mixed short-Q/long-GR results retained;no runtime/default change.
[Evidence](results/2026-09-07-framework-qwen4exp-mmq-token64.json).

Three-promotion combined default: HE PP 210.71/226.11/214.05,
TG 19.41/18.68/16.78 — Vulkan lead PP 1.61/1.74/1.94x, TG 1.30/1.33/1.44x.
Family ledger: MoE 8.40s / linear 4.45s / GR 3.42s / QSA 1.33s / GDN 0.81s
at code-p4096 (device total 18.53s, 1.85x).
[Evidence](results/2026-09-08-framework-qwen4exp-current-default-baselines-v3.json).

Weight-exact iu8 Q5_1 down promoted: the largest MoE kernel owner
(3.2s at p4096) replaced by an iu8-WMMA chain with risk+repair at
multiplier 16 — bit-identical to the pair2 parent in practice (12/12 state
gate, 72/72 trajectories) with prefill +1.9-3.0% on every case.
[Evidence](results/2026-09-08-framework-qwen4exp-q51-iu8-ab.json).

R2/R3 refresh at clean 20a63e689, both promotions: HE PP204.24/221.26/210.74,
TG19.15/18.58/16.39 — p4096 TG +18.2% versus the pre-ordered-v2 packet,
Vulkan TG lead1.500x at p4096. Protocol matched on both engines (1 warmup
+3 reps); HE's repetition-order drift makes its 3-rep average conservative
versus its first-rep rate (~18.0 at p4096) while Vulkan is flat (0.12% CV).
Family ledger: decode QSA 2.617 vs 3.161ms (0.849x, hipEngine faster);
device decode total 46.5ms (1.101x); MoE 1.388x is the top decode owner.
R3: drift is not clock/thermal/CPU-frequency; v2 repetition-stable to0.4%;
canonical third-rep sag not reproduced under controlled fresh-prefill
structure (harness-sequenced; hardware ruled out).
[Evidence](results/2026-09-08-framework-qwen4exp-current-default-baselines-v2.json).

Exact ordered-v2 QSA decode promoted:production three-pass 1.154ms/layer
(scores401/coeff177/values533us) -> v2 0.179ms/layer (32/14/110us), 6.45x
bit-exact; p4096 A/B TG +7.1..+24.8% per case (aggregate+16.5%), 72 exact,
state/full-KV gate passes, short contexts and prefill neutral.
[Evidence](results/2026-09-08-framework-qwen4exp-qsa-ordered-v2-production.json).

Post-promotion combined-default dbb33a527/chunk1024 (iu8-risk route active) versus pinned halo-box b212548e0:
HE PP205.95/221.15/210.42,TG19.53/18.88/13.87;
Vulkan PP347.14/396.31/421.93,TG25.77/25.34/24.46.
PP lead narrows to 1.687/1.791/2.006x; p4096 TG is variance-heavy
(first-two reps 14.4, third-rep sag to 12.0-13.2, max TG CV10.12%
vs the paired A/B's decode-neutral result - unattributed packet drift).
108 trajectories repeat within engines;sequential screen,not statistical
closure. Serial stage33m.
[Evidence](results/2026-09-08-framework-qwen4exp-current-default-baselines-post.json).

Fresh combined-default95df2c3a9/chunk1024 versus pinned halo-box b212548e0:
HE PP190.94/201.82/186.03,TG19.79/19.34/14.93;
Vulkan PP342.90/393.68/420.95,TG25.60/25.38/24.55.
108 trajectories repeat within engines;sequential screen,not statistical
closure. All engines have cases above2% CV;HIP max PP CV13.71%.
[Evidence](results/2026-09-07-framework-qwen4exp-current-default-baselines.json).

MMQ bank-first loop rejected:nearflat512/small positive1024 medians,
but mixed arm-order evidence.80 pairs exact,22 tests;VGPR184->192.
Candidate removed,production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-mmq-bank-first-rejected.json).

MMQ scale-hoist rejected:actual qkv/Q projection screen0.319-0.338x
at512/1024 rows,80 exact pairs,22 tests. VGPR184->256,
scratch0->1132B;candidate removed,production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-mmq-scale-cache-rejected.json).

One-pair screening calibration:two training/two held-out Framework
chunk1024 packets give empirical first-pair error factors1.0352 PP/
1.0340 request. Held-outs stay within envelope but do not establish
all-case early promotion. Diagnostic only; no confidence guarantee.
[Evidence](results/2026-09-07-framework-qwen4exp-screen-calibration.json).

Q5_1 row16 publication rejected:two-bank512/1024 screen0.429x/0.412x,
40 exact pairs,9 tests;no spills but larger LDS. Candidate removed,
production row8 unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-q51-row16-rejected.json).

GDN wave normalization promoted on actual-model owner saving:
serial p4096~487->467ms across four categories,378 calls/756 measured
pairs exact,all call means faster. Full-suite throughput remains mixed
nearzero; no new headline rate. Strict/tiled paths unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-gdn-wave-norm-owner.json).

GDN wave-norm full-model qualification:72 exact trajectories,
PP+0.010%/+0.139%/-0.044%,mixed request-case means. No headline win
established; kernel retained default-off pending actual-model owner timing.
[Evidence](results/2026-09-07-framework-qwen4exp-gdn-wave-norm-model.json).

GDN wave-normalization admission:five chunk1024 full-logit/state/KV cases
exact,21/84 serial-prefix calls,zero decode;18 CPU tests. Both binders0.
Corrected harness count36->21 reflects existing tiled suffix,not widening.
[Evidence](results/2026-09-07-framework-qwen4exp-gdn-wave-norm-state.json).

GDN exact wave-tail normalization candidate:Hk16/Hv48/D128 synthetic
512/1024 tokens2.812->2.699ms /5.574->5.358ms (~4% kernel gain),
60 measured pairs exact. Scratch24->36B; no runtime/default change.
[Evidence](results/2026-09-07-framework-qwen4exp-gdn-wave-norm.json).

Q4 two-block prefetch rejected:actual layer3 gate/up+SiLU screen
0.910x/0.909x at512/1024 tokens,40 pairs exact;14 tests.
VGPR88->112,no scratch; candidate removed,production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-q4-block-pair-rejected.json).

Post-Q5_1-row-publication family refresh,clean e7024541b/chunk1024:
p4096 four-category FFN11.231->10.281s (-8.46%),total22.196->21.227s
(-4.36% snapshot). Linear4.523s,GR3.414s,QSA2.068s,GDN0.826s.
12 phases fully attributed; Vulkan profiles reused,not fresh throughput.
[Evidence](results/2026-09-07-framework-qwen4exp-post-q51-row-publish-family.json).

Q5_1 per-row publication promoted:chunk1024 full12-case PP512/1024/4096
181.824->189.634 (+4.296%)/191.750->200.824 (+4.732%)/
177.070->184.724 (+4.323%).72 exact,all prefill/request averages improve;
total request1.024648x,TG-0.012%/-0.048%/-0.201% explicit.
[Production evidence](results/2026-09-07-framework-qwen4exp-q51-row-publish-production.json).

Q5_1 per-row publication admission:five chunk1024 full-logit/state/KV
cases exact,25/100 prefill calls,zero decode/final owners;16 CPU tests.
Historical default-off admission; production result above supersedes it.
[State evidence](results/2026-09-07-framework-qwen4exp-q51-row-publish-state.json).

Q5_1 per-row publication kernel candidate:two-bank512/1024 screen
1.413x/1.523x; captured mixed512 routing1.498x.60 pairs exact,
22 tests pass,scratch36->0B. No default change; model throughput gate pending.
[Evidence](results/2026-09-07-framework-qwen4exp-q51-row-publish.json).

Q5_1 first-wave reduction rejected before model admission:
actual-weight paired-down screen0.809x/0.798x at512/1024 tokens,
all40 pairs exact.21 tests pass; production unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-q51-wave-tail-rejected.json).

Q8 paired-load candidate rejected and removed:full12-case PP
+0.433%/+1.664%/+1.865%, but one prefill/nine request cases regress;
p4096 TG -14.822%,total request0.975227x.72 trajectories exact.
Production unchanged; decode slowdown cause unproven.
[Evidence](results/2026-09-07-framework-qwen4exp-q8-prefetch2-rejected.json).

Historical Q8 paired-load gate admission:five chunk1024 full-logit/state/full-KV
cases exact,36/144 prefill calls,zero decode calls/final owners.
Subsequent throughput rejection above supersedes this admission.
[State evidence](results/2026-09-07-framework-qwen4exp-q8-prefetch2-state.json).

Historical exact Q8 paired-load kernel candidate, layer0/4 gates at1024 rows:
10.909->7.992ms /10.893->7.998ms; independent layer20 pressure screen
11.078->8.096ms. All180 pairs exact, VGPR72->80/no scratch.
K640 shared-down loses; subsequent model gate rejects the candidate.
[Evidence](results/2026-09-07-framework-qwen4exp-q8-prefetch2.json).

Post-Q8-register chunk1024 family refresh at cleancc3d48a70:
four-category p4096 FFN11.356->11.231s, linear4.515s, GR3.429s,
QSA2.071s, GDN0.835s; total22.281->22.196s (-0.38% snapshot).
All12 phases fully attributed; Vulkan profiles explicitly reused.
Not a new external throughput comparison or single-change A/B.
[Family evidence](results/2026-09-07-framework-qwen4exp-post-q8-register-family.json).

Q8 down register reuse promoted at chunk1024: full12-case PP512/1024/4096
181.424->182.969 (+0.851%)/191.973->193.319 (+0.701%)/
177.663->178.812 (+0.647%).72 exact trajectories, all12 prefill/request
averages improve; total request1.004743x, weakest only1.000040x.
Max PP/TG CV1.181%/3.356%; no causal decode claim.
[Production evidence](results/2026-09-07-framework-qwen4exp-q8-down-register-production.json).

Q8 down register-weight kernel candidate:compact37.373->32.127ms,
mapped37.228->30.808ms,40 exact pairs/both orders positive.
18 kernel tests pass,VGPR24->32/no scratch. Default-off admission also
passes30 CPU tests and five chunk1024 full-logit/state/KV cases exactly;
compact/mapped engagement verified, zero decode calls/final owners.
Historical admission; subsequent production result above supersedes pending A/B.
[State evidence](results/2026-09-07-framework-qwen4exp-q8-down-register-state.json).
[Evidence](results/2026-09-07-framework-qwen4exp-q8-down-register.json).

Router shuffle rejected after full12-case A/B:PP+0.357%/+0.168%/+0.253%
but one prefill/four request cases lose.72 exact trajectories;candidate
removed,production unchanged. No favorable rerun.
[Evidence](results/2026-09-07-framework-qwen4exp-router-shuffle-rejected.json).

Router shuffle model admission at chunk1024:five cases exact for full
logits/routing/state/KV;48/192 prefill calls,zero decode/final owners.
Both binders0;canonical throughput gate remains.
[Evidence](results/2026-09-07-framework-qwen4exp-router-shuffle-state.json).

Exact router shuffle-tail kernel candidate:layer0/27 at1024 rows
3.043->2.635ms /3.051->2.648ms,80 pairs exact,both orders positive.
16 tests pass,resources unchanged. Model gates pending,default unchanged.
[Evidence](results/2026-09-07-framework-qwen4exp-router-shuffle.json).

Chunk1024 full family refresh at `fc947658a`:p4096 FFN12.698->11.356s,
GR3.755->3.404s;QSA1.922->2.070s. Snapshot includes mapped-Q8 and
chunk promotions,not single-change attribution. All12 phases pass
coverage/state/lifecycle;Vulkan profile explicitly reused.
[Family evidence](results/2026-09-07-framework-qwen4exp-post-chunk1024-family.json).

Qualified gfx1151 UD-Q4_K_XL production now defaults to chunk1024:
full-suite long prefill+7.87%/+8.18%,72 exact trajectories and full
state/KV/native-c2/public8K gates pass. p4096 decode-1.72% and short-work
fluctuations retained explicitly;no new external comparator row.
[Promotion evidence](results/2026-09-07-framework-qwen4exp-chunk1024-promotion.json).

Chunk1024 native-context/c2 allocation passes:two262144-context runners,
106.87GB tracked,1.46GB scratch margin before reserve,zero final owners.
Allocation only,not native-length inference;scoped promotion recorded above.
[Evidence](results/2026-09-07-framework-qwen4exp-chunk1024-native-c2-memory.json).

Full-category chunk512->1024 screen:PP1024176.71->190.61 (+7.87%),
PP4096162.80->176.11 (+8.18%);p512-0.053% neutral-work control.
72 exact trajectories;all long requests faster,but p4096 decode-1.72%
and small p512 request losses remain explicit. Subsequent scoped promotion
and native/c2 qualification are recorded above.
[Evidence](results/2026-09-07-framework-qwen4exp-chunk1024-full.json).

Chunk1024 state gate:all12 cases exact for full logits/four decode steps/
recurrent state/full KV;coverage verified,zero final owners. Shared larger
allocation;native/c2 memory and full-category throughput gates remain.
[Evidence](results/2026-09-06-framework-qwen4exp-chunk1024-state.json).

Framework code-only chunk512->1024 screen:PP1024179.23->190.61
(+6.35%),PP4096168.06->177.26 (+5.48%);p512 neutral.
18 trajectories exact,zero final owners;shared larger-capacity allocation.
Default unchanged pending full categories/state/KV/memory gates.
[Evidence](results/2026-09-06-framework-qwen4exp-chunk1024-code.json).

| Framework UD-Q4_K_XL / BF16 KV mapped Q8 down | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 178.770 -> 181.065 (+1.284%) | 175.601 -> 178.108 (+1.427%) | 161.575 -> 164.150 (+1.594%) |

All72 trajectories exact,every prefill/request case improves,total1.00962x.
No new allocation;TG-0.059%/+0.031%/+0.239% incidental.
Max PP CV3.027%;not a new external comparator row.
[Production evidence](results/2026-09-06-framework-qwen4exp-q8-mapped-down-production.json).

Earlier mapped Q8 down admission:five full-logit/state/KV cases exact,
1/8 enabled prefill calls,zero decode/final owners. Current-call map
ownership explicit;both binders0 at admission,subsequent A/B above passes.
[State evidence](results/2026-09-06-framework-qwen4exp-q8-mapped-down-state.json).

Mapped Q8 down screen:layer2 weights with borrowed code/mixed layer0
counts80.728->37.969ms /80.566->37.420ms (2.126x/2.153x),40 pairs
exact. Reuses existing kernel and map ABI;model gates subsequently passed.
[Evidence](results/2026-09-06-framework-qwen4exp-q8-mapped-down.json).

Post-raw-MMQ-vector full owner refresh at `eee086e25`:p4096 four-category
linear4.762->4.556s,GR4.254->3.755s (-4.34%/-11.73% snapshot changes).
FFN12.698s remains largest;all12 phases have100% attribution and clean
teardown. Vulkan profile explicitly reused,not a new throughput comparison.
[Family evidence](results/2026-09-06-framework-qwen4exp-post-raw-vector-family.json).

| Framework UD-Q4_K_XL / BF16 KV raw MMQ vector staging | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 173.204 -> 179.037 (+3.367%) | 170.840 -> 175.707 (+2.849%) | 157.211 -> 161.879 (+2.969%) |

All72 trajectories exact,every prefill/request case improves,total1.01730x.
TG-0.354%/-0.064%/-0.214% retained,no new allocation;max PP CV2.929%.
Not a new external comparator row.
[Production evidence](results/2026-09-06-framework-qwen4exp-mmq-raw-vector-production.json).

Earlier raw MMQ vector model admission passes five full-logit/state/KV cases:
242/1936 enabled prefill calls,zero decode/final owners. Both binders0 at
admission;subsequent canonical gate above passes.
[State evidence](results/2026-09-06-framework-qwen4exp-mmq-raw-vector-state.json).

Raw MMQ vector kernel screen:GR/query/output512 complete chains
1.891->1.371 /6.452->5.293 /2.891->2.229ms,all120 pairs exact.
25 tests pass,resources unchanged,no sidecar. Model gates subsequently passed.
[Evidence](results/2026-09-06-framework-qwen4exp-mmq-raw-vector.json).

Q4 cooperative residual staging rejected:61.357ms versus exact17.403ms;
no-unroll59.887ms and LDS-padding57.152ms still lose. Reference-exact,
not strict-exact;cooperative code removed,production unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-cooperative-rejected.json).

Q4 two-plane WMMA diagnostic:gate/up BF16 agreement89.66%->99.65%,
post-SiLU82.46%->99.37% on one actual-weight fixture,but all tested
widths lose to exact pair2. T2 reference only;no model/default change.
[Numerical and negative timing evidence](results/2026-09-06-framework-qwen4exp-q4-residual-wmma-reference.json).

Q4 paired-input layout rejected:packing+gate/up+SiLU17.470->22.938ms,
exact and both orders slower. Consumer itself regresses despite VGPR88->72;
packer costs only0.184ms. Candidate removed,production unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-input-pair-rejected.json).

Q4 wave-metadata scalarization rejected:VGPR88->80 but actual gate/up+
SiLU17.478->17.490ms,order-sensitive and exact. Candidate removed;
production unchanged,no full-model A/B spent.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-wave-meta-rejected.json).

Full post-Q5_1-register owner refresh at clean `932af5889`:four-category
p4096 FFN13.442->12.813s (-4.68% snapshot delta),linear4.762s,GR4.254s.
All12 phases pass100% attribution,matched roots and clean teardown.
Vulkan profile reused explicitly;not a new throughput comparison.
[Family evidence](results/2026-09-06-framework-qwen4exp-post-q51-register-family.json).

| Framework UD-Q4_K_XL / BF16 KV Q5_1 register reuse | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 168.518 -> 173.392 (+2.892%) | 165.910 -> 170.780 (+2.936%) | 153.381 -> 157.547 (+2.716%) |

All72 trajectories exact;all prefill/request cases improve,total1.01790x.
Aggregate TG+0.212%/+0.012%/+0.434% incidental;private scratch36B
explicit,tracked peak unchanged. Not a new external comparator row.
[Production evidence](results/2026-09-06-framework-qwen4exp-q51-register-cache-production.json).

Earlier Q5_1 register-cache model admission:five full-logit/state/KV cases exact,
25/200 enabled prefill calls,zero decode/final owners. Both binders0 at
admission;subsequent canonical gate above passes.
[State evidence](results/2026-09-06-framework-qwen4exp-q51-register-cache-state.json).

Earlier Q5_1 K640 register reuse kernel screen: captured code/mixed512
two-bank projections34.450->28.195ms /33.756->27.819ms
(1.222x/1.213x),all40 pairs exact.17 GPU tests;private scratch36B
and96 VGPR explicit. Subsequent full-model gates passed.
[Evidence](results/2026-09-06-framework-qwen4exp-q51-register-cache.json).

Q5_1 decoded-LDS cache rejected: actual captured-routing two-bank projection
34.449->58.987ms (+71.23% time),exact and both orders slower. Candidate
removed;production unchanged,no model A/B spent.
[Evidence](results/2026-09-06-framework-qwen4exp-q51-weight-cache-rejected.json).

| Framework UD-Q4_K_XL / BF16 KV fresh combined-default screen | p512 PP / TG | p1024 PP / TG | p4096 PP / TG |
| --- | ---: | ---: | ---: |
| hipEngine production | 168.58 / 19.64 | 166.86 / 19.01 | 155.89 / 14.89 |
| halo-box Vulkan target | 346.78 / 26.12 | 397.38 / 25.69 | 421.63 / 24.83 |
| halo-box HIP diagnostic | 307.38 / 21.45 | 393.31 / 20.95 | 355.00 / 19.18 |

Clean `5104604e1`,same pinned halo-box;all108 trajectories repeat and
teardown clean. Sequential screening,not statistical closure. Per-case
SD/CV/range/drift retained;max HE PP/TG CV2.78%/4.62%.
[Current baseline/variance evidence](results/2026-09-06-framework-qwen4exp-post-vec4-baselines.json).

Full post-MMQ-vector owner refresh at clean `1e89361d5`: p4096 four-category
non-GR linear5.363->4.770s (-11.07% snapshot delta),FFN13.442s,GR4.268s.
All12 phases have100% coverage,matched decode roots and zero final owners.
Vulkan profile explicitly reused;not a new throughput comparison.
[Family evidence](results/2026-09-06-framework-qwen4exp-post-vec4-family.json).

| Framework UD-Q4_K_XL / BF16 KV MMQ vector staging | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 164.712 -> 168.040 (+2.021%) | 162.186 -> 165.711 (+2.173%) | 150.246 -> 153.335 (+2.056%) |

All72 trajectories exact;every prefill/request case improves,total1.01205x.
TG-0.180%/-0.038%/-0.349% retained;no new memory. Existing prepacked
MMQ scope only;not a fresh Vulkan comparison.
[Production evidence](results/2026-09-06-framework-qwen4exp-mmq-vec4-production.json).

Earlier MMQ vector staging model admission passed five exact full-logit/state/KV
cases:72/576 prefill calls,zero decode/final owners. Both binders were0;
the subsequent canonical12-case gate above passes and promotes it.
[State evidence](results/2026-09-06-framework-qwen4exp-mmq-vec4-state.json).

Earlier MMQ vector activation staging kernel screen: actual QKV/SSM complete chains
at512 rows improve5.196->4.022ms (1.292x)/2.857->2.156ms (1.325x).
All80 pairs exact, both orders positive;25 tests pass. Same VGPR/LDS/scratch.
Subsequent model gates passed; promotion evidence is above.
[Evidence](results/2026-09-06-framework-qwen4exp-mmq-activation-vec4.json).

Q5_K bundle rejected after the complete12-case A/B: all72 trajectories exact,
but five prefill and six request-wall cases regress. Candidate removed;
retained production defaults unchanged.

| Framework UD-Q4_K_XL / BF16 KV rejected Q5_K bundle | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> rejected candidate | 165.556 -> 165.781 (+0.136%) | 163.883 -> 163.842 (-0.025%) | 151.007 -> 151.462 (+0.301%) |

Mixed case signs and drift preclude retention; this is not a new topline.
[Rejection evidence](results/2026-09-06-framework-qwen4exp-q5k-bundle-rejected.json).

Q4 row4/output4 activation-reuse retile rejected as a blanket replacement:
captured layer3/mixed0.992x versus layer0/code1.008x,exact. Candidate removed;
retained production unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-row4-pair4-rejected.json).

Full six-case/twelve-phase owner refresh at `c075a6692` is complete.
Four-category p4096 FFN13.437s,linear5.363s,GR4.251s;all phase ownership/
decode-root/state/lifecycle gates pass. Earlier Vulkan is explicitly reused.
[Generated full-family evidence](results/2026-09-06-framework-qwen4exp-post-fold-pair-family.json).

| Framework UD-Q4_K_XL / BF16 KV folded Q5_1 pair | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 161.799 -> 164.954 (+1.950%) | 160.478 -> 162.953 (+1.543%) | 147.876 -> 150.680 (+1.896%) |

All72 trajectories exact;every prefill/request case improves. Aggregate
TG-0.359%/-0.318%/-0.140% retained;no new persistent allocations.
[Production evidence](results/2026-09-06-framework-qwen4exp-q51-fold-pair-production.json).

Earlier folded Q5_1 pair admission passed five exact full-logit/state/KV
cases:25/200 prefill calls,zero decode calls/leaks. Promotion evidence is above.
[State evidence](results/2026-09-06-framework-qwen4exp-q51-fold-pair-state.json).

Folded Q5_1 pair-reduction candidate: captured code/mixed512 two-bank screens
40.002->34.404ms (1.163x)/39.123->33.729ms (1.160x),exact.
Small-row order regression excludes that scope;model gates pending.
[Evidence](results/2026-09-06-framework-qwen4exp-q51-fold-pair.json).

Post-Q8-bundle code4096 attribution confirms32 bundled calls/1.208s.
FFN14.104s,linear5.360s,GR4.249s remain dominant; code-only diagnostic
against reused Vulkan,not a new full-category or causal timing comparison.
[Owners](results/2026-09-06-framework-qwen4exp-post-q8-bundle-family.json).

| Framework UD-Q4_K_XL / BF16 KV Q8 bundled reduction | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 160.762 -> 162.095 (+0.829%) | 158.892 -> 159.958 (+0.671%) | 147.110 -> 148.240 (+0.768%) |

All72 trajectories exact; every case improves prefill/request wall. Aggregate
decode-0.041%/-0.011%/-0.085% retained explicitly; no new allocations.
[Production evidence](results/2026-09-06-framework-qwen4exp-q8-down-bundle-production.json).

Earlier Q8 bundle admission passed five exact full-logit/state/KV cases;
4/32 prefill calls,zero decode calls/leaks. Promotion evidence is above.
[State evidence](results/2026-09-06-framework-qwen4exp-q8-down-bundle-state.json).

Q8 down bundled-reduction kernel candidate:43.003->37.343ms (1.152x) on
layer4 actual weights/counts; second weight bank confirms1.153x with borrowed
routing. Exact; runtime defaults unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q8-down-bundle.json).

Post-fold128 code4096 attribution verifies200 candidate calls; FFN14.266s,
linear5.350s and GR4.237s remain dominant. Code-only, reused Vulkan,
diagnostic instruments; the full-category snapshot is separately labeled.
[Owners](results/2026-09-06-framework-qwen4exp-post-fold128-family.json).

| Framework UD-Q4_K_XL / BF16 KV Q5_1 fold128 promotion | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 159.222 -> 160.363 (+0.716%) | 156.767 -> 158.300 (+0.978%) | 145.546 -> 146.878 (+0.915%) |

All72 trajectories exact; all12 prefill/request walls improve. Tiny per-case
decode decreases preserved; no intrinsic decode gain or added allocation.
[Production evidence](results/2026-09-06-framework-qwen4exp-q51-fold128-production.json).

Earlier Q5_1 fold128 admission passed five full logits/state/KV cases:
25/200 calls in enabled prefill, zero decode calls/leaks; promotion is above.
[State evidence](results/2026-09-06-framework-qwen4exp-q51-fold128-state.json).

Q5_1 fold128 kernel candidate: actual two-bank down with captured code/mixed
routing41.501->40.236ms (1.031x)/40.624->39.219ms (1.036x), exact.
Runtime defaults unchanged; model admission pending.
[Evidence](results/2026-09-06-framework-qwen4exp-q51-fold128.json).

Q5_1 simultaneous pair reduction rejected: exact but0.661x at512 tokens
on two actual down banks. Production remains unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q51-dual-reduce-rejected.json).

Post-Q8-row4 code4096 attribution confirms32 production calls. FFN14.679s,
linear5.370s, GR4.254s remain dominant; this is a code-only diagnostic refresh
against reused Vulkan, not new throughput or the full-category overview.
[Joined owners](results/2026-09-06-framework-qwen4exp-post-q8-down-family.json).

| Framework UD-Q4_K_XL / BF16 KV Q8-down row4 promotion | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Same-residency parent -> production | 158.216 -> 159.516 (+0.822%) | 155.729 -> 156.718 (+0.635%) | 144.452 -> 145.470 (+0.705%) |

All72 trajectories exact; every case improves prefill and request wall.
Small per-case decode decreases remain in the packet; no intrinsic decode
gain claimed. No additional sidecars, zero final allocations.
[Production evidence](results/2026-09-06-framework-qwen4exp-q8-down-row4-production.json).

Q8 down row4 default-off model gate: five cases pass full logits/state/KV
and four decode steps exactly; candidate runs only in prefill, final owners0.
Clean12-case throughput A/B remains pending.
[State evidence](results/2026-09-06-framework-qwen4exp-q8-down-row4-state.json).

| Framework Q8 down row4 kernel candidate | Parent -> candidate | Gate |
| --- | --- | --- |
| Layer4 weights / layer4 code4096 counts | 47.805 -> 43.175ms (1.107x) | Exact |
| Layer30 weights / borrowed layer4 mixed4096 counts | 47.254 -> 41.546ms (1.137x) | Exact; not layer30 routing |

Kernel candidate only; full-model gates and production promotion pending.
[Evidence](results/2026-09-06-framework-qwen4exp-q8-down-row4.json).

Q4 fixed K2560/N640 screen: exact but near-flat1.003x/1.004x on real
layer3/0 routing, with candidate-first order reversals. Removed, no promotion.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-shape-rejected.json).

| Framework current HIP graph census, UD-Q4_K_XL/BF16 KV | Captured graph activity | Diagnostic result |
| --- | --- | --- |
| code4096 prefill / live4097 decode | 0 prefill launches;48 decode graphs/625 nodes | Prefill337ms non-kernel residual; decode1.35-1.43ms intra-graph gaps |

No PM4 speedup measured; prefilling remains kernel-dominated. Decode token/state
repeats and teardown pass.
[Census](results/2026-09-06-framework-qwen4exp-wilkin-graph-census.json).

Q4 packed LDS cache rejected: actual layer3/captured routing0.646x, exact;
VGPR88->128 and LDS4608->12800 bytes. Production unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-lds-cache-rejected.json).

Q4 packed-nibble cache also rejected:0.404x parent throughput; volatile
metadata variant0.136x. Both exact, both256 VGPR; latter spills1208 bytes.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-packed-cache-rejected.json).

Q4 full decoded-weight register cache rejected: real layer3/captured mixed4096
routing gives0.666x parent throughput, exact; VGPR88->168 with no spills.
[Evidence](results/2026-09-06-framework-qwen4exp-q4-weight-cache-rejected.json).

Opposite GR RB2/H4 column reuse also rejected:512-row attention1.006x,
FFN0.996x, exact but order-dependent. No runtime change.
[Evidence](results/2026-09-06-framework-qwen4exp-gr-col-reuse-rejected.json).

GR constant-accumulator row reuse rejected: real attention/FFN up at512
rows is0.847x/0.841x parent throughput, exact. Candidate removed.
[Evidence](results/2026-09-06-framework-qwen4exp-gr-row-reuse-rejected.json).

| Framework UD-Q4_K_XL / BF16 KV routing diagnostic | Coverage | Gate |
| --- | --- | --- |
| Real Q4/Q5_1 pair boundaries | code512 + four4096 categories;1683 boundaries | Three-arm logits/state exact; zero final allocations |

Q4 p4096 medians9-12 active rows;88.7-91.7% of rows are in experts with>8
rows. No new throughput claim; captured-count replay still uses synthetic
activations. [Evidence](results/2026-09-06-framework-qwen4exp-real-routing.json).

Qwen4Exp tool/grammar development checks: short15 scenarios93/100;
structured-output6 scenarios83/100. Model-choice failures remain; not a
full69-case qualification or throughput comparison.
[Evidence](results/2026-09-06-framework-qwen4exp-tools-grammar.json).

Native-capacity short-context check (2051->262144 allocated tokens):
p512/p1024 decode-0.066%/-0.095%, prefill-0.737%/-0.238%;48/48 trajectories
exact. Public serving now resolves native262144 on Framework through memory
admission; c2 completions/chat8K retrieval and over-limit rejection pass.
No new256K-length inference claim.
[Capacity A/B](results/2026-09-06-framework-qwen4exp-context-capacity-ab.json).
[Serving/boundary gates](results/2026-09-06-framework-qwen4exp-native-context-final.json).

| Framework UD-Q4_K_XL / BF16 KV incremental promotion | p512 PP | p1024 PP | p4096 PP |
| --- | ---: | ---: | ---: |
| Q8 MMQ prepack, same-residency parent -> production | 156.707 -> 157.748 (+0.664%) | 154.396 -> 155.375 (+0.634%) | 143.903 -> 144.736 (+0.579%) |

All72 trajectories exact; all12 prefill cases improve. Mixed512 request wall
loses0.14%;11 others improve. Extra memory1.67GiB, preparation0.107s.
No decode-kernel or new external parity claim.
[Production evidence](results/2026-09-06-framework-qwen4exp-mmq-prepack-production.json).

GR-specific MMQ64x128 rejected: real layer0/4 rows512 complete-chain speedups
0.722x/0.720x, exact. Production unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-mmq64n128-rejected.json).

Direct Q5_1 metadata also rejected (0.910x/0.921x at64/512 tokens);
production unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q51-direct-meta-rejected.json).

Q5_1 pair2 wave-tail screen rejected (0.949x/0.974x at64/512 tokens);
production and retained rates unchanged.
[Evidence](results/2026-09-06-framework-qwen4exp-q51-wave-reduce-rejected.json).

| Incremental Framework UD-Q4_K_XL / BF16 KV result | p512 PP | p1024 PP | p4096 PP | Gate |
| --- | ---: | ---: | ---: | --- |
| GR wave-scale production, same-residency parent -> candidate | 156.017 -> 156.711 (+0.445%) | 153.748 -> 154.285 (+0.350%) | 143.419 -> 143.908 (+0.341%) | 72/72 exact; all12 request walls improve |

[GR production evidence](results/2026-09-06-framework-qwen4exp-gr-wave-production.json).
Not a new external baseline or intrinsic decode-speed claim.
The [post-MMQ family refresh](results/2026-09-06-framework-qwen4exp-post-mmq-family.json)
at clean `ef63870f9` passes all12 phase captures with100% coverage. P4096
mean FFN14.433s, non-GR linear5.367s and complete GR4.282s remain the main
prefill costs. Earlier Vulkan captures are explicitly reused; this is
diagnostic attribution, not an additional A/B speedup.

<!-- moved from benchmarks/README.md: ## Current default notes -->
the argmax ranking 8/8 (torch bf16 5/8), max rel 0.24% (bf16 3.5%).
The fp16 path is fixture-gated against the torch fp32 oracle (query
embedding cos 0.9999986, MaxSim within 0.01%); a strict fp32 path passes
the same oracle at 1e-5 tolerances, with a registered strict-elementwise
fallback (HIPENGINE_EVIE_STRICT_ELEMENTWISE). Full optimization history
(15.62 s -> 1.13 s)
in the artifacts
([sprint](results/gfx1151-evie-4p5b-fp16-perf-sprint-2026-09-09.json),
[cluster8](results/gfx1151-evie-4p5b-cluster8-recurrence-2026-09-10.json)).

<!-- moved from benchmarks/README.md: ### W7900 Qwen3.8 `Q4_K_M` direct engine c1-c8 -->
Aggregate prefill drops from c1 to c2 and then stays flat because one request
prefills its 512 rows in a single slab while wider groups split into slot-fair
bounded rounds against the 256-row prefill scratch. Tracked peak grows about
0.85 GiB per added request, so the c8 shape does not fit a 24 GB card.
No long-context setting is qualified for a 24 GB RX 7900 XTX. The 2026-09-06
startup probe served one request at 3,072 context tokens and failed to start at
4,096, with no measured BF16-versus-INT8 difference, but it sampled memory
outside the prefill and decode peaks and never checked the live context length,
so those points are not a published ceiling. Rerun condition: a repaired
[`gguf_context_ceiling_probe.py`](../scripts/gguf_context_ceiling_probe.py)
([`capacity notes`](../docs/campaigns/QWEN38-27B-GFX1100-24GB-CAPACITY.md),
[`probe artifact`](results/2026-09-06-rx7900xtx-qwen38-c1-context-ceiling.json)).
Evidence: [`direct c1-c8 sweep`](results/2026-09-06-gfx1100-qwen38-q4km-direct-c1c8-sweep.json).

<!-- moved from benchmarks/README.md: ### Agentic quality (quality-only; no speed claim) -->
All repeat/control/ownership gates pass; failures are model-owned, so no
implementation is retained. [`Final`](results/2026-08-26-zbook-agentic-quality2-campaign-final.json).
Strix Halo Qwen3.8 `Q4_K_M` automatic MTP is restricted to its verified
strict/BF16/C1/B3/raw-greedy key; other scopes use K0/AR.
[`Serving closure`](results/2026-08-26-gfx1151-qwen38-q4km-mtp-serving-s5-closure.json).
Qwen3.8 `Q4_K_S` defaults to FP16 recurrent state with FP32 rollback; its exact
DMS sidecar remains default-off pending serving gates. [`DMS`](../docs/reference/DMS.md).

Agentic quality is quality-only: Qwen3.8-27B `Q4_K_M` scores **50/68 (73.53%)**
with 64/64 valid calls; no runtime mechanism is retained.
[`Final`](results/2026-08-26-zbook-agentic-quality2-campaign-final.json).
Generation-2 automatic serving remains K0: gfx1151 P9 is exact 540/540 but c2/c4
are 0.6975x/0.5843x AR; gfx1100 exact speculative cells remain behind direct.
[`Closure`](results/2026-08-26-gfx1151-specdec2-perf-campaign-closure.json) ·
[`Recovery`](../docs/campaigns/MTP-CONCURRENCY2-RECOVERY.md).

<!-- moved from benchmarks/README.md: ## Benchmark harness catalog -->
## Benchmark harness catalog

Compare only matching harness scopes. ✓ marks a reported axis; blanks are
unmeasured. **AR/MTP/Prefill/Decode/Mem/Conc** mean true autoregressive,
speculative, prompt, generation, memory, and concurrency respectively. Use the
hermetic target-architecture wrapper; see `docs/BENCHMARK.md`.

| Harness (`scripts/`) | What it answers | AR | MTP | Prefill | Decode | Mem | Conc | Canonical entrypoint |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | --- |
| `qwen35_readme_sweep.py` | Single-request prefill/decode/memory per shape (llama-bench-style), one resident session, per-shape reset | ✓ | | ✓ | ✓ | ✓ | | `--engine gguf --model <model> --backend hip_gfx1151 --workloads 512/128 1K/128 ...` |
| `qwen4exp_canonical_ar_bench.py` | Exact-token Qwen4Exp cross-engine p512/p1024/p4096 prefill plus context-conditioned tg128, output hashes, and comparison artifact | ✓ | | ✓ | ✓ | | | `hipengine --model-root <model>` or `llamacpp --server-bin <binary> --model <part1>` |
| `qwen4exp_profile_gap.py` | Exact-fixture prefill ROCTX roles, launch/copy/allocation census, lifecycle, and separate selected-expert telemetry | | | ✓ | | ✓ | | `--mode prefill --case-id code-p512 --profile --role-markers` |
| `qwen4exp_context_decode_profile.py` | Restored exact live-context transition roles, complete mutable-state hashes, per-bucket lifecycle, and allocation census | ✓ | | | ✓ | ✓ | | `--live-count 513 1025 4097 --repetitions 3 --profile --role-markers` |
| `qwen4exp_llamacpp_exact_profile.py` | Exact-token pinned llama.cpp prefill and cached single-transition decode under direct rocprof, selected by monotonic bounds | ✓ | | ✓ | ✓ | | | `--case-id code-p512 --case-id code-p1024 --case-id code-p4096` |
| `qwen4exp_mtp_head_profile.py` | Isolated Qwen4Exp MTP full-Q8 draft/head/D2H timing and selected-head Amdahl ceiling | | ✓ | | ✓ | ✓ | | `--output <json>` |
| `qwen35_gguf_bench.py` | GGUF c=1 AR prefill/decode, fresh resident session per run, HIP-graph decode | ✓ | | ✓ | ✓ | ✓ | | `--model <model> --prompt-length 512 --decode-tokens 128` |
| `gguf_true_ar_category_bench.py` | True no-MTP AR baseline over the mtp-bench category suite (the legitimate MTP speed denominator) | ✓ | | ✓ | ✓ | | | `--model <model> --prompts benchmarks/prompts/mtpbench-code-general-ja.jsonl` |
| `gguf_mtp_category_bench.py` | MTP category matrix over budgets 1..8 with guarded objective extraction; attach a true-AR baseline for ratios | | ✓ | | ✓ | | | `--budgets 1,3,5 --objective-budget b5` |
| `gguf_mtp_long_context_gate.py` | Eager-native MTP correctness vs serial-exact teacher across context/page/budget/acceptance boundaries; optional real host-proposal AR-ID gate (no speed claim) | ✓ | ✓ | | | | | `--cycle-ends 1016-1032,4K --candidate-budgets 1,2,3 --fail-on-fail` |
| `gguf_ar_mtp_suite.py` | One-command AR-vs-MTP decode ratio over the category suite under one enforced decode config | ✓ | ✓ | | ✓ | | | `--scope partial --output <json>` |
| `specdec2_perf_bridge.py` | Current-source Generation-2 true AR vs staged SPECDEC2 plus C1 direct control; complete/decode timing, ownership stages, physical C/K, exact IDs, and ROCTX leaf mode | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | `--backend hip_gfx1151 --concurrency 1 --budgets 1,2,3 ...` then separate `--concurrency 2,4 --budgets 2 ...` |
| `qwen35_batch_retained_bench.py` | **PARO-path** compact c>N batch decode; aggregate + per-request tok/s, equality vs c1, optional MTP draft depth | ✓ | ✓ | | ✓ | ✓ | ✓ | `--batch-size 8 --decode-tokens 128` |
| `qwen35_batch_gguf_diagnostic.py` | GGUF c>N generated-token **correctness** equality vs independent c1 (no throughput claim) | ✓ | | | | | ✓ | `--rows 8 --execute` |
| `server_f1_concurrency_bench.py` | Matched gfx1151 F1 HTTP concurrency through c32; profile-aware throughput, SLOs, routes, control, and memory | ✓ | | | ✓ | ✓ | ✓ | `--engine hipengine --model <model> --concurrencies 1,2,4,8,17,32` |
| `gguf_concurrency_baseline.py` | GGUF c1 + explicit serial c2/c4 timing controls (Phase-A route baseline) | ✓ | | ✓ | ✓ | | ✓ | `--model <model> --concurrencies 1,2,4` |
| `mtp-bench.py` | llama.cpp-compatible MTP prompt-suite benchmark (server economics); can wrap hipEngine verifier economics | ✓ | ✓ | | ✓ | | | `--mode hipengine-current` |
| `exact_token_generation.py` | Direct/HTTP generated-token identity gate (correctness, not throughput) | ✓ | ✓ | | | | | `direct --model-path ...` then `http --oracle ...` |
| `benchmark_matrix.py` | Join exact-token direct/server rows into a validated matrix report | ✓ | ✓ | | | | | `build --manifest ...` |

Keep this catalog synchronized whenever a harness gains a measured axis.

<!-- moved from benchmarks/README.md: ## Current Generation-2 qualification -->
The canonical W7900 packet retains physical c1/c2/c4/c8 and logical c1-c32:
all nine fixed/ragged/load/cancel/overload/recovery/soak workloads pass 210/210
correctness-accounted rows, bounded overload, complete admission/reclaim, and
zero final ownership or tracked-memory delta. Exact Qwen3.8 physical c1-c8 and
its planar-Q6 row8 kernel are also retained; detailed rows remain in the
benchmark changelog and result artifacts.

<!-- moved from benchmarks/README.md: ## Qwen3.8-Flash-Next implementation-first status -->
## Qwen3.8-Flash-Next implementation-first status

Fresh combined-default Framework `gfx1151` baseline, UD-Q4_K_XL/BF16 KV,
four categories, p512/p1024/p4096 + tg128:

| Engine | p512 PP / TG | p1024 PP / TG | p4096 PP / TG |
| --- | ---: | ---: | ---: |
| hipEngine | 153.96 / 19.38 | 152.30 / 18.75 | 142.03 / 14.42 |
| halo-box Vulkan | 316.28 / 25.27 | 391.68 / 25.30 | 425.72 / 24.51 |
| halo-box HIP | 282.76 / 21.08 | 368.33 / 20.56 | 351.08 / 18.83 |

Weighted tok/s,36 samples per engine, all outputs repeat, clean teardown.
All lanes exceed2% per-case CV somewhere; these are sequential screening
comparisons, not statistical parity.
[Frozen baseline evidence](results/2026-09-05-framework-qwen4exp-refreshed-baselines.json).

The completed same-host family alignment covers six prompts and both phases.
It identifies FFN/linear/GR as the largest prefill gaps and QSA as the largest
decode gap; HIP kernel sums and Vulkan query intervals remain diagnostic.
[Generated family evidence](results/2026-09-05-framework-qwen4exp-family-alignment.json).
The post-Q8 current-HE refresh keeps that ranking, with linear5.551s,
GR4.362s and FFN14.445s at p4096; the Vulkan profile is explicitly reused,
not remeasured. [Updated family packet](results/2026-09-05-framework-qwen4exp-post-q8-family.json).

Standalone GR up+sigmoid+mean screen, actual weights, rows512, no memory
preconditioning:

| Weight | Parent (ms) | Candidate (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Layer0 attention up | 3.338 | 3.234 | 1.032x |
| Layer0 FFN up | 3.331 | 3.207 | 1.039x |
| Layer4 attention up | 3.320 | 3.204 | 1.036x |
| Layer4 FFN up | 3.313 | 3.209 | 1.032x |

F32 gate/mixed bits exact,20 tests pass, both order strata positive at512;
small-row order reversals are disclosed. Model admission pending.
[GR screen](results/2026-09-06-framework-qwen4exp-gr-wave-scale.json).

Latest retained Q8 wave-scale production A/B, normal model execution:

| Prompt | Parent prefill | Wave-scale prefill | Gain |
| --- | ---: | ---: | ---: |
| 512 | 154.29 | 155.45 | +0.75% |
| 1024 | 151.67 | 153.43 | +1.17% |
| 4096 | 141.58 | 143.41 | +1.29% |

Tok/s on Framework, UD-Q4_K_XL/BF16 KV. All72 trajectories exact; all12 cases
improve prefill and complete-request wall, with zero final allocations.
Decode drift remains: no intrinsic decode improvement or new external
parity claim. Full A/B33m53s, without synthetic memory preconditioning.
[Q8 production](results/2026-09-05-framework-qwen4exp-q8-wave-scale-production.json).
The earlier microbench's order reversal remains recorded in its
[separate evidence](results/2026-09-05-framework-qwen4exp-q8-wave-scale.json).

The larger Q4 row-batch screen is rejected: exact RB16/32 variants lose
against RB8 in all12 final actual-weight, synthetic-routing cells across
tokens512/1024/2048. Production is unchanged.
[Screen evidence](results/2026-09-05-framework-qwen4exp-q4-rowbatch-rejected.json).

The preceding Q4 output-pair retention remains part of the baseline:

| Shape | Parent prefill | Q4 pair prefill | Gain | Decode before -> after |
| --- | ---: | ---: | ---: | ---: |
| p512 | 145.21 | **153.78** | **+5.90%** | 19.385 -> 19.383 |
| p1024 | 142.82 | **151.21** | **+5.87%** | 18.556 -> 18.512 |
| p4096 | 134.01 | **141.30** | **+5.44%** | 13.113 -> 12.899 |

All rates are tok/s on Framework `gfx1151`, UD-Q4_K_XL/BF16 KV, four
categories and tg128. This is a same-residency incremental A/B with all72
trajectories exact, all12 prefill cases positive, and complete-request wall
speedups of1.67-3.90% per case. Decode losses of0.23%/1.63% at p1024/p4096
are retained under the owner's prefill-first direction and remain open work.
Both arms drift; this is not a stable absolute decode comparison or external
parity claim. Full A/B elapsed34m53s; teardown is zero.
[Full timing and promotion evidence](results/2026-09-05-framework-qwen4exp-q4-pair-production.json).

The preceding serial-GDN admission improved prefill9.50-10.55% and remains
part of this baseline. Its separate decode tradeoff is preserved in its
[GDN evidence](results/2026-09-05-framework-qwen4exp-gdn-register-production.json).

The preceding Q5_1 pair2 admission improved prefill3.73-4.17% and remains
part of this measured baseline.
[Pair2 evidence](results/2026-09-05-framework-qwen4exp-q51-pair-production.json).

The prior promoted combination remeasured at121.14 pp/s on the code-p4096
diagnostic (not an all-category refresh). The original standalone Q5_1 output-
pair candidate reduces two actual down banks at tokens512 from about54.5
to43.5 ms (1.253x), exact outputs; the full model result is above.
[Combined profile and Q5_1 screen](results/2026-09-05-framework-qwen4exp-q51-pair.json).

Production retains exact page256 QSA and bundled-Q4 prefill under the
2026-09-05 owner decision to take the prefill gains and optimize decode next.
Strict keeps the prior owners. Separate component A/B measurements are:

| Component | Shape | Prefill before -> after (tok/s) | Gain | Decode change |
| --- | --- | ---: | ---: | ---: |
| Bundled Q4 | p512 | 123.34 -> 127.62 | +3.47% | -0.23% |
| Bundled Q4 | p1024 | 121.47 -> 125.33 | +3.18% | -0.06% |
| Bundled Q4 | p4096 | 97.34 -> 99.72 | +2.45% | -0.64% |
| H256 wave QSA | p4096 | 97.83 -> 116.70 | +19.29% | -0.48% |

These are separate same-residency component runs, not additive gains or
combined throughput. The measured hot-decode tradeoffs remain open work.
[Promotion and evidence](results/2026-09-05-framework-qwen4exp-prefill-promotion.json).

The original standalone exact Q4 gate/up bundled publication screen reduces the actual-weight
gate/up+SiLU boundary at tokens512 from30.39 to24.97 ms (1.217x), all pairs
exact. Timing variability and whole-model admission remain open; this is
not a production gain.
[Q4 bundle](results/2026-09-05-framework-qwen4exp-q4-bundle.json).

The current same-host comparator screen ran on the Framework Desktop (physical
host `gfx1151`, machine ID `55ea6c509d0b49eea8de7094a1023668`, Ryzen AI Max+
395 / Radeon 8060S) with the verified four-part Unsloth `UD-Q4_K_XL` artifact,
BF16 K/V, one warmup, and three measured requests per canonical case:

| Engine | p512 pp/tg128 | p1024 pp/tg128 | p4096 pp/tg128 | Repeatability |
| --- | ---: | ---: | ---: | --- |
| hipEngine production + exact Q5_K row4, HIP (later same-residency A/B) | **122.57 / 19.97** | **121.47 / 19.25** | **97.85 / 15.29** | **12/12**, cross-arm exact |
| hipEngine production `c0cfdc3ef`, HIP | 118.44 / 19.92 | 117.79 / 19.22 | 95.14 / 15.21 | **12/12** |
| Upstream llama.cpp `4d9176092`, HIP | 283.85 / 21.06 | 367.97 / 20.79 | 395.02 / 19.63 | **11/12** |
| Upstream llama.cpp `4d9176092`, Vulkan | 230.35 / 24.94 | 305.47 / 24.59 | 357.44 / 23.53 | **11/12** |
| halo-box master `b212548e0`, HIP | 265.69 / 21.02 | 368.90 / 20.50 | 356.62 / 18.63 | **12/12** |
| halo-box master `b212548e0`, Vulkan | **298.97 / 24.92** | **369.72 / 24.52** | **402.46 / 23.47** | **12/12** |

The two upstream lanes vary on `mixed_ja_en-p4096`. Every external lane also
exceeds 2% maximum per-case coefficient of variation on at least one metric,
so this is a screening result, not a frozen closure target. Do not compare
these rates as old-to-new deltas against `zbook`. Exact commands, binary and
model hashes, per-sample rates, and output hashes are in the
[Framework comparator packet](results/2026-09-05-framework-gfx1151-qwen38-flash-next-current-comparators.json).

The row4 row is a later same-host internal A/B, not a paired rerun against
the external lanes. Its own parent rates are 118.92/117.72/95.42 pp/s:
prefill improves 3.07%/3.19%/2.55%, all 72 measured trajectories are exact,
max per-case prefill CV is 0.23%, and teardown is clean.
[Production evidence](results/2026-09-05-framework-qwen4exp-row4-production.json).

The original H256 sparse-attention standalone screen at
24Q/2KV/D256 and selected stride2051, rows512 attention measures
171.93→28.02 ms (6.14x), with exact parent output bits. This leaf ratio is
not a whole-model gain.
[QSA candidate](results/2026-09-05-framework-qwen4exp-qsa-h256-wave.json).

Its full-suite internal A/B measures p4096 prefill 97.83→116.70 tok/s
(+19.29%), but decode 15.27→15.20 (-0.48%). All 72 trajectories are exact;
the candidate initially stayed default-off pending focused decode followup. An English
128-step probe also matches full logits and complete K/V, but is not a
replacement for the original timing protocol.
[Full-suite audit](results/2026-09-05-framework-qwen4exp-qsa-fullsuite-audit.json).

The isolated English rerun has flat decode, but its subset initially reversed
the original arm order. That diagnostic does not waive the full-suite finding;
the harness now preserves original fixture indices for focused comparisons.
[Subset-order audit](results/2026-09-05-framework-qwen4exp-qsa-subset-order-audit.json).

The corrected-order three-case rerun still finds mixed-language decode
down 0.64%; English/Japanese are effectively flat and all 18 trajectories
are exact. A 2880 MHz clock snapshot during the affected section is a
lead, not a causal diagnosis. The later owner decision accepts the measured tradeoff.
[Corrected followup](results/2026-09-05-framework-qwen4exp-qsa-corrected-followup.json).

The standalone page256-addressing sibling reduces rows512 attention from
28.13→27.56 ms versus the generic wave candidate, with both arms exact.
This does not establish a power benefit or clear the whole-model decode gate.
[Page256 screen](results/2026-09-05-framework-qwen4exp-qsa-page256.json).

External phase telemetry reproduces page256's late mixed decode loss and
records lower after-arm clocks (about 2880–2882 versus 2898 MHz). It is
correlation, not yet a causal proof or promotion.
[Phase clocks](results/2026-09-05-framework-qwen4exp-qsa-phase-clocks.json).

A separate mixed p4096 control holds every sampled phase at2700 MHz:
prefill93.01→112.25 tok/s (+20.69%), decode14.800→14.798 (−0.017%), exact
outputs. This supports an operating-point effect but is not promotion at
the original setting; 2900/2900 high policy was restored.
[Fixed-clock control](results/2026-09-05-framework-qwen4exp-qsa-fixed-clock-control.json).

The subsequent Framework code-case owner diagnostic at `cf9c55920` has 100%
role coverage and traced/unprofiled final-logit equality:

| Diagnostic | code-p512 | code-p4096 |
| --- | ---: | ---: |
| Unprofiled prefill wall (s) | 4.306 | 43.046 |
| Routed MoE device time (s) | 2.402 | 19.024 |
| QSA device time (s) | 0.042 | 8.983 |
| GDN device time (s) | 0.489 | 3.906 |

No optimization or new paired comparator verdict is claimed.
[Owner refresh](results/2026-09-05-framework-gfx1151-qwen38-flash-next-owner-refresh.json).

Framework standalone Q5_K grouped-row4 gate/up, including its device map,
screens at 30.022→24.391 ms (64 rows) and 239.491→107.911 ms (512 rows),
with bit-exact paired outputs. This is a development-tree primitive result,
not a runtime promotion or whole-model gain.
[Candidate evidence](results/2026-09-05-framework-qwen4exp-q5k-grouped-row4.json).

Earlier implementation-calibration evidence was collected on physical host
`zbook` (Ryzen AI Max+ Pro 395 / Radeon 8060S, `gfx1151`). The pinned artifact
runs through public `LLM.generate()` under the strict c1/greedy text scope.
Frozen same-artifact llama.cpp PR #27742 full logits over all 10 canonical
code/general-English/general-Japanese/mixed prompts measured:

| Artifact | Context scope | Mean / p95 / p99 / max KL ↓ | Top-1 | Tracked peak / after close |
| --- | --- | ---: | ---: | ---: |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | real ≤2,051-token canonical text gate | **0.01406 / 0.04154 / 0.04776 / 0.04931** | **10/10** | 82.718 GB / **0 B** |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | predeclared eight category heldouts, matched BF16 K/V | **0.00987 / 0.02331 / 0.02766 / 0.02874** | **8/8** | same residency / **0 B** |

The pinned 111.335-GB/four-hash artifact owns one 28.800-GB sparse-mmap PLE
table and 82.523 GB hot weights. Exact batching passes 687/687 rows; the strict
prefill default chunk is now 512 (PLE staging capacity plumbed to the chunk;
previously silently capped at 256): same-session counterbalanced sweeps give
p508 **8.458→8.270 s (-2.22%)** and p1012 **17.062→16.751 s (-1.82%)** with
identical logits SHAs, and natural 16K improves to **341.177 s / 47.989 tok/s**
with the full gate passing (prior chunk-256 steady rows were p508 58.466 and
p1006 55.046 tok/s).

The earlier `zbook` exact-token screen fed all engines the same four category
prompts at p512/p1024/p4096 and measured 128 decode transitions after each
prefix:

| Engine | p512 pp/tg128 | p1024 pp/tg128 | p4096 pp/tg128 | Repeatability |
| --- | ---: | ---: | ---: | --- |
| hipEngine current production (PF-5 GDN tile-16 after arm) | **89.87 / 14.81** | **88.97 / 14.77** | **72.93 / 12.39** | 12/12 deterministic; one-residency cross-mode exact; 12/12 prefill-positive |
| hipEngine current production (PF-1/PF-3 after arm) | **89.34 / 14.84** | **88.54 / 14.79** | **72.58 / 12.40** | 12/12 deterministic; one-residency cross-mode exact |
| hipEngine pre-PF baseline (`37d59564…`, HB-1 retained arm) | 83.37 / 14.32 | 82.91 / 14.27 | 69.20 / 12.18 | 12/12 deterministic; cross-arm exact; historical |
| Upstream Vulkan `f1793c1c4`, queue/repack/fit-off | 200.01 / 24.39 | 241.84 / 21.33 | 266.58 / 18.98 | 12/12 exact; noisy p512/p1024 rows |
| Patched-upstream HIP `f1793c1c4` | 235.89 / 17.75 | 306.51 / 16.99 | 283.73 / 14.89 | 12/12 deterministic; cross-arm exact; non-stock loader |
| Halo-box base `6c84c7d5` + loader patches | 223.89 / 17.66 | 308.28 / 16.88 | 301.62 / 14.90 | 12/12 deterministic; cross-arm exact; short-shape drift |
| Halo-box PR11 `a7ad7b7f` + loader patches, fresh matched-BF16 screen | **240.11 / 18.04** | **324.64 / 17.24** | **349.49 / 15.10** | 12/12 deterministic; p512/p1024 prefill unstable; p4096 stable |
| EngramHalo HIP `1423f689` | 234.84 / 17.44 | 314.98 / 17.04 | 381.17 / 15.99 | p512/p1024 exact; p4096 fails |
| Nathan Vulkan `ad914eb`, queue/repack/fit-off | 360.23 / 24.34 | 357.61 / 21.10 | 351.85 / 19.01 | diagnostic: 0/12 exact |
| apepojken Vulkan `843d575` | 291.73 / 23.21 | 375.23 / 22.42 | 397.43 / 22.25 | diagnostic: 8/12 exact |

Nathan produced 16 different outputs from 16 identical-prompt requests;
apepojken varies on four canonical cases; EngramHalo varies on one p4096 case.
Their affected rates remain diagnostics rather than correctness-valid targets.
Pristine upstream HIP did not finish loading in two 1,800-second attempts, so the
measured patched-upstream lane is explicitly non-stock. The fresh halo-box
screen exactly matches the HB-1 BF16 configuration and binary; its maximum
per-case prefill CV is **10.0%/9.7%/1.26%** at p512/p1024/p4096, so only the
p4096 row satisfies the ≤2% stability rule. The previous retained halo-box arm
was 246.55/343.48/354.21 pp/s; the fresh −2.61%/−5.49%/−1.33% shift confirms
that short-shape absolute comparisons need counterbalanced thermal pairs.

This remains a screening refresh, not section-6 closure: five same-thermal
competitor pairs and 4K MTP remain open. Current production's maximum per-case
CV in the one-residency packet is **1.64% prefill / 1.07% decode**. The Vulkan
rows were refreshed with their entitled graphics queue, repack, and fit-off
configuration; upstream p512 prefill/decode and p1024 prefill also remain too
noisy to freeze the closure target.
[`PF-1/PF-3 production refresh`](results/2026-09-04-gfx1151-qwen38-flash-next-halo-pf13-production-refresh.json),
[`halo-box HB-1 comparison`](results/2026-09-02-gfx1151-qwen38-flash-next-halo-box-hb1.json),
[`current P12 packet`](results/2026-09-02-gfx1151-qwen38-flash-next-p12-validation-packet.json),
[`generated report`](results/2026-09-02-gfx1151-qwen38-flash-next-p12-validation-report.md),
[`canonical AR screening`](results/2026-08-30-gfx1151-qwen38-flash-next-canonical-ar-screening.json),
[`entitled Vulkan refresh`](results/2026-09-02-gfx1151-qwen38-flash-next-entitled-vulkan-canonical-refresh.json).

Frozen halo-box HB-base/PR11 exact profiles confirm that the PR activates its
Q4/Q8 MMQ retunes, prompt top-10 compaction, weighted top-10 sum, 32-warp GDN,
and selected elementwise/recurrent specializations on the binding Q4 payload.
Routed-compact/J48/J64, shared-mul-add, and Q8-KV attention paths are inactive.
The largest isolated trace change is p4096 GDN core kernel sum
**2,139.377→647.976 ms**; it is diagnostic pending HB-3 operation-complete
matched pairs. [`halo-box HB-2 census`](results/2026-09-02-gfx1151-qwen38-flash-next-halo-box-hb2.json).
HB-3 stops before timing: pinned operation harnesses pass their exposed cases,
but **0/5 active families** currently share an identical cross-engine fixture,
dtype/layout contract, and operation boundary. No mechanism ratio or candidate is
reported. [`halo-box HB-3 blocker`](results/2026-09-02-gfx1151-qwen38-flash-next-halo-box-hb3-blocked.json).

The 2026-09-04 remediation resolves the PF-1/PF-3 review blocker. One committed
harness kept a single generator resident and toggled both exact routes in ABBA
orders reversed across adjacent cases. Weighted prefill improves
**86.62→89.34 (+3.13%)**, **85.88→88.54 (+3.09%)**, and
**70.80→72.58 tok/s (+2.51%)** at p512/p1024/p4096; all 12 cases improve and
all 72 measured trajectories are exact across modes. Decode changes
−0.15%/+0.13%/−0.07%. Production again selects PF-3 Q5_1 M1 and PF-1 grouped
Q8_0 down; strict retains the preceding registered owners. PF-4's fused-combine
whole-model rejection remains provisional, and the Q4_K M1/PF-5 w32 kernel
losses remain valid.
[`Production refresh`](results/2026-09-04-gfx1151-qwen38-flash-next-halo-pf13-production-refresh.json),
[`Review plan`](../worklog/entries/20260904T100046.831998Z-lhl-qwen4exp-halo-box-campaign-review-511155.md).

The 2026-09-05 PF-5 closure promotes the exact GDN token-tile-16 prefill owner
(binding Hk=16/Hv=48/D=128) as the production default inside the colwarps gate
after a fail-closed, engagement-verified one-residency A/B: weighted prefill
**89.435→89.873 (+0.49%)**, **88.553→88.966 (+0.47%)**, and
**72.661→72.929 tok/s (+0.37%)** at p512/p1024/p4096 with all 12 cases
non-negative, 72/72 cross-mode exact outputs, and per-case prefill CV ≤1.6%.
The binding-shape leaf wins 23.3%/29.1%/35.3% at rows 16/64/512, bit-exact in
outputs and final FP32 state. The columnwarp parent stays registered for
non-envelope shapes and the `HIPENGINE_QWEN4_EXP_GDN_TILE16_PREFILL=0` opt-out;
serial strict remains the registered fallback. The first same-day A/B was
invalidated as a no-op (the runner bypassed the replaced registry key, so both
arms ran the parent) and is superseded. Scaling the loop's 0.3037 screening
baseline by the measured code-only geomean infers ~0.3045; the frozen-halo
screening metric itself is refreshed at the next stable-clock closure verify.
[`PF-5 tile-16 promotion A/B`](results/2026-09-05-gfx1151-qwen38-flash-next-pf5-gdn-tiled16-whole-model-ab.json),
[`Hv48 correction`](../worklog/entries/20260905T022638.146026Z-lhl-qwen4exp-pf5-gdn-tiled16-hv48-correction-c178a9.md).

The frozen p508 role/API profile still puts hipEngine versus llama HIP device
kernels at **5.959 vs 1.625 s (3.67×)** and decode at **48.63 vs 38.90
ms/output (1.25×)**. The main p508 owners are MoE **3.161 s** (layers 0–26:
**2.526 s**), GDN **634.94 ms**, and QSA **110.49 ms**. The largest single miss
is layer-2 Q5_K gate/up at **301.47 vs 15.38 ms**. Decode submits **1,195
direct kernels plus 48 MoE graphs/token**; 625 additional rows/token are
graph-expanded nodes. A strict, layer-local stateful graph diagnostic now
captures one complete 34-kernel GDN+MoE physical layer: output and all request
state owners remain exact through four replays, while synchronized layer wall
falls **4.051→1.258 ms (3.22x)**. A chained layers-0..2 rung is likewise exact
and contracts **9.801→3.896 ms (2.52x)**. A fixed-position layers-0..3 mixed
GDN/QSA diagnostic remains device-state/output exact at **12.160→4.955 ms
(2.45x)**. Its advancing-position successor passes positions 8–11 across
position/context, K/V, QSA index, GDN state, and output at **13.882→4.974 ms
(2.79x)**. An eight-layer successor adds active PLE and a second QSA owner and
remains exact at **26.739→10.112 ms (2.64x)**. The all-physical-layer rung
covers active PLE, all 48 layers, all 12 QSA owners, and 136 device-state owners
at **154.346→57.900 ms (2.67x)** without reproducing third-replay corruption.
The complete host-staged transition then adds generated-token PLE publication,
embedding, final full-vocabulary head, device argmax, and token feedback: the
changing-token trajectory and 138 owners are exact; reset→replay and forced-
eager→graph resumption also pass. The probe-local 194.758-ms eager arm disables
the shipped per-layer MoE cache and adds a script loop, so its 3.15x ratio is
retired. The follow-up strict runner measures **68.855 ms** with shipped MoE
graphs and **143.989 ms** without them, but imports the **61.910-ms** graph row
from the separate probe process. Therefore the derived **1.112x/6.945 ms is not
a named-production A/B** and P8 remains admission-pending. Device argmax versus
host full-logit D2H differs by at most 0.35 ms with a sign flip; steady
allocation growth and teardown pass.
[`named denominator`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-production-denominator.json),
[`stateful layer graph`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-stateful-layer-graph.json),
[`three-layer segment`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-gdn-segment3-graph.json),
[`mixed fixed-position segment`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-mixed-segment4-graph.json),
[`advancing mixed segment`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-advancing-mixed-segment4-graph.json),
[`eight-layer segment`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-advancing-segment8-graph.json),
[`all 48 physical layers`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-all48-graph.json),
[`full host-staged transition`](results/2026-09-01-gfx1151-qwen38-flash-next-p8-full-transition-graph.json).

The current exact-token impact packet fully attributes p512/p1024/p4096 and
live-513/1025/4097. hipEngine versus patched llama HIP device sums are
**5.972/11.196/54.762 s vs 1.926/2.990/10.838 s** prefill and
**51.062/53.262/87.732 ms vs 41.009/41.110/44.005 ms** decode. At p4096,
QSA alone is **10.229 s vs 0.526 s** prefill and **35.587 vs 0.591 ms** decode.
Every hipEngine role window is 100% attributed, both family ledgers have zero
generic remainder, exact decode state/lifecycle gates pass, and median active
experts are 333/327/325 of 512. The old 41.6% remainder was incomplete table
coverage. The patched llama CSVs flushed and hashed, but rocprof required forced
exit after flush, so comparator subwindows remain diagnostic attribution.
[`canonical impact profile`](results/2026-09-01-gfx1151-qwen38-flash-next-canonical-impact-profile.json).

The first retained impact-ranked unit replaces the serialized H256 p4096 QSA
attention owner with an exact three-pass path: parallel incumbent-order QK
scores, one global selected-order online-softmax coefficient recurrence, and
independent output-column weighted-V recurrences. Across four canonical p4096
categories and 12 counterbalanced tg128 pairs, complete decode improves
**93.912→80.061 ms/token (1.173x)**; every pair wins, the aggregate 95% ratio
interval is **1.170–1.176**, and full logits/IDs remain exact. The named trace
records all three expected kernels, reduces the QSA role **36.304→20.913
ms/token**, attributes 100% of device time, allocates nothing in the measured
windows, and tears down to zero. This retained row does not replace the
five-pair section-6 closure baseline.
[`exact ordered QSA decode`](results/2026-09-02-gfx1151-qwen38-flash-next-p6-qsa-ordered-decode.json).

A durable isolated-route recheck reopens the layer-2 grouped-WMMA candidate:
the p508 trace cuts layer-2 MoE **371.10→88.13 ms (4.21×)** and Q5_K gate/up
**279.86→16.66 ms**. Same-process p508 improves **90.25→95.06 tok/s
(+5.34%)**; all 20 category-balanced p512 pairs improve, with per-category
means **+4.83% to +5.20%** and every five-pair 95% CI above 1.0. Each route is
repeat-exact and keeps the same final top-1 token, but full logits differ. The
complete 450-row gate then **rejects** the T2 candidate: overall mean/p95/max KL
`5.03e-4/2.65e-3/0.01238` and 446/450 top-1 pass, as do every category,
repeat/state, and lifecycle checks, but the binding prefill-last/prefill-to-c1
mean KL is **0.001179 > 0.001**. The route remains default-off; c2 and depth
promotion gates were not run because they cannot compensate for this failure.
[`P1 layer-2 rejection`](results/2026-08-31-gfx1151-qwen38-flash-next-p1-layer2-grouped-profile-rejected.json).

The fresh P2 split keeps current production default-off for that candidate and
profiles layers 0–26 at **2.366 s**: exact Q4/Q5_K gate/up **1.200 s**, exact
Q5_1/Q8 down **1.152 s**, and activation plus routing/shared tails only
**13.25 ms**. Layers 3–26 alone retain **1.849 s**; active experts span 166–298
with median 9 rows per active expert. The next exact/T1 work therefore targets
multi-row weight reuse/output tiling in both projection halves, not the <0.6%
tail. Telemetry was collected separately and its D2H wall is excluded.
[`P2 early-MoE profile`](results/2026-08-31-gfx1151-qwen38-flash-next-p2-early-moe-profile.json).

The P3 split names another **1.670 s** of primary p508 roles outside routed MoE:
GR projection/read **709.32 ms**, Q8 `attn_qkv+attn_gate` **532.36 ms**, router
**181.91 ms**, `ssm_out` **137.84 ms**, and shared projections **121.61 ms**.
The first operation-complete target is the 36-layer qkv+gate boundary; it must
preserve current qkv-MMQ and exact-gate arithmetic or qualify a declared T1
pair, with both singleton routes retained as fallbacks. The first extension—Q8
MMQ on the omitted K2560/N6144 gate—wins **1.0352x** p508 and passes all
numerical scopes, but is rejected because candidate state repeat 1 differs from
repeats 2–3 on the first prompt. Ignoring the first same-schedule run as warmup
is not a valid production rule; exact coltile remains default. The next P3
subunit fuses GR sigmoid materialization with gated mean for rows <=256. It
removes one launch per GR read and improves clean counterbalanced
p508+128-step decode **14.162→15.111 tok/s (1.0670x, 95% CI
1.0543–1.0797)**. The complete T0 gate
is exact: **450/450 logits, 18/18 state/task prompts, three repeats, and clean
teardown**. Rows >256 remain unfused after a rows508 primitive loss. The
multirow F32 router projection also reuses each weight row across four prompt
rows while preserving dense arithmetic: clean p508 improves **89.689→91.121
tok/s (1.0160x, 95% CI 1.0143–1.0177)**, with 450/450 logits and 18/18 state/task
prompts exact. c1 remains on the dense owner. The rows>256 GR-up composite also
preserves the exact Q8 reduction while emitting sigmoid gates and branch mean:
clean p508 improves **91.158→91.600 tok/s (1.00484x)** and code-p1024
**88.754→89.239 tok/s (1.00547x)**, with 450/450 logits and 18/18 state/task
prompts exact. P4 also promotes the exact fixed256/precomputed-offset/vector2
QSA dense owner: the real primitive improves **6.846→2.485 ms (2.755x)**,
clean p508 **91.529→92.442 tok/s**, and code-p1024 **89.150→90.634 tok/s**, with
the complete exact/state/task gate passing. P5 moves normal greedy top-1 to the
device: Python-visible D2H falls from **993,280 to 8 bytes/token (124,160x)**
with 450/450 logits, 18/18 generated task sequences, compact state, physical-c2
outputs, and lifecycle exact. Resident-token chaining and normal-AR hidden-copy
elision then reduce the ledger from **28 to 26 blocking copies/token** while
preserving 12 async copies. The p508+128-step wall ratio is neutral at
**1.00343x (95% CI 0.98776–1.01909)**; this is a transfer-boundary retention,
not a wall-speed claim. The current P12 canonical p512/p1024/p4096 production snapshot is
**83.35/82.93/69.20 pp/s** and **14.18/14.16/12.16 tg/s**, all 36 measured
samples deterministic with zero teardown. Named strict is
**61.05/60.32/52.56 pp/s** and **13.52/13.43/9.47 tg/s**; its three-repeat
variance prevents a closure-rate claim.
[`P3 Q8-gate rejection`](results/2026-08-31-gfx1151-qwen38-flash-next-p3-q8-mmq-attn-gate-rejected.json).
[`P3 fused GR`](results/2026-08-31-gfx1151-qwen38-flash-next-p3-gr-sigmoid-mean.json).
[`P3 F32 router tile4`](results/2026-08-31-gfx1151-qwen38-flash-next-p3-router-f32-tile4.json).
[`P3 GR up+sigmoid+mean`](results/2026-08-31-gfx1151-qwen38-flash-next-p3-gr-up-sigmoid-mean.json).
[`P4 QSA dense fixed256`](results/2026-08-31-gfx1151-qwen38-flash-next-p4-qsa-dense-fixed256.json).
[`P5 device argmax`](results/2026-08-31-gfx1151-qwen38-flash-next-p5-device-argmax.json).
[`P5 current canonical AR`](results/2026-08-31-gfx1151-qwen38-flash-next-p5-current-canonical-ar.json).

P6 localizes the long-context cliff to indexed QSA activation. Identical
transition medians at live counts 2,051/2,052/4,097 are **66.61/95.88/96.02
ms**. The boundary adds **30.77 ms** of profiled kernel time; sparse attention
alone adds **27.47 ms**, while score/top-k adds **0.92 ms**. The nearly flat
2,052→4,097 result points to the fixed ~2K selected-attention budget rather than
continued context growth. [`P6 context profile`](results/2026-08-31-gfx1151-qwen38-flash-next-p6-context-transition-profile.json).

A same-weight external-fork refresh built EngramHalo HIP `1423f689` and
Nathan Vulkan `ad914eb` locally. BF16-KV p508/p1012/tg32 shape rows are
**296.12/362.72/17.62** and **413.04/396.25/23.85 tok/s**; Nathan's local
build agrees with its v0.7.2 payload within 1%. These are historical
`llama-bench` shape diagnostics, not exact-prompt or source-only A/B rows. Nathan
lazy-on/off averages **413.04/329.23 p508 (1.255x)** but converges by p1012;
an Engram MTP diagnostic is 1.128x complete-wall at 94.55% acceptance but only
**9/10** AR-message exact, so it is not a valid speed target.
[`external fork refresh`](results/2026-08-30-gfx1151-qwen38-flash-next-external-fork-refresh.json).

The cross-engine survey adds a 160-row, full-vocabulary, same-GGUF packet.
Current upstream HIP is 160/160 top-1 and effectively identical to frozen
#27742 HIP. EngramHalo is 159/160 with mean/max KL **9.85e-4/0.01431**.
Upstream Vulkan, Nathan, and apepojken are each 159/160 versus frozen HIP, but
Nathan is effectively identical to upstream Vulkan (160/160, mean KL about
**2e-10**) and apepojken remains 160/160 versus upstream Vulkan at mean/max KL
**0.00109/0.01576**. This localizes Nathan's failure to multi-step execution
rather than broad static math. Short Q8-KV apepojken MTP is **1.807x**
complete-wall at 92.8% acceptance but only **9/10** AR-message exact, matching
EngramHalo's failing prompt. Nathan MTP is provisionally **1.161x** at 95.45%
acceptance, but AR and MTP each self-repeat only 9/10 and just **8/10** prompts
match across both repeats of both modes. All affected speed rows are invalid as
targets. The survey also compares upstream/fork test coverage and
absolute-quality evidence.
[`Strix Halo survey artifact`](results/2026-08-31-gfx1151-qwen38-flash-next-strix-halo-survey.json).

The previous GDN decode-all claim is **invalid**: its selector was unreachable,
so the packet compared the strict owner to itself; the 16.2 tok/s helper also
used all-layer DP4A rather than admitted safe43. Wiring the actual candidate
costs **6.832 ms/token plus a 0.117-ms tail**, versus **2.454 ms/token** for the
retained GDN owner, and lowers full decode. Commit `15a436766` clears the dead
binder route. Prefill colwarps 27–47 remains certified. Current
production/strict manifests are `9e27fec0…` / `42509601…`; omitted routes stay
strict.
The certified
compact-WMMA MoE suffix (layers 27–47: Q4_K dual gate/up + Q5_1 down on the
f16-WMMA matrix-core kernels, tile 16×16; replaces the ds4-MMQ suffixes and
strict owners on those layers; `HIPENGINE_QWEN4_EXP_PRODUCTION_MOE_PREFILL=1`)
passes the complete 450-row/three-repeat packet at KL
mean/p95/p99/max `2.79e-4/1.53e-3/3.49e-3/5.98e-3`, **446/450 top-1** (all
scopes ≥ 98.67%), exact repeat/state, 18/18 repeat-exact free generation
(4 task-valid divergences), exact c2 with zero teardown, and improves paired
p508/p1012 **6.572→6.287 s (-4.34%, 80.82 tok/s)** /
**13.398→12.694 s (-5.26%, 79.73 tok/s)**. The layer-27 boundary is the
maximal envelope-admissible suffix (full-layer WMMA screens at mean 5.9e-3).
The certified GDN column-warp suffix (llama gated_delta_net layout, layers
27–47; 4.58× per launch, −17.1%/−15.7% paired p508/p1012, supersedes
peer-GDN) and the iu8-WMMA gate/up suffix (layers 35–47 within the WMMA-MoE27
route; exact Q4_K q values + 3 residual activation planes + min-offset
ds-trick) passes the complete packet at KL mean/p95/p99/max
`2.62e-4/2.20e-3/4.34e-3/5.52e-3`, **446/450 top-1**, zero scope failures,
exact repeat/state, 18/18 repeat-exact free generation (15/18 strict-exact),
exact c2 with zero teardown, and improves paired p508/p1012
**7.430→6.650 s (-10.5%)** / **15.260→13.469 s (-11.7%)** over the f16
production stack under matched conditions; the binder selects it via
`HIPENGINE_QWEN4_EXP_Q4_IU8_PREFILL=1` (layers 35–47). Current natural 16K improves **946.999→341.177 s (-63.96%, 47.989 tok/s; chunk-512 gate**
re-passed with retrieval/oracle/transactional/teardown exact) with every
binding control exact; 64K historical evidence is retained but not rerun because
47.989<100 tok/s. 262K is capacity-only (91.126 GB tracked), not inference. Q8 MTP is exact on 10/10
prompts but remains opt-in at **0.955x AR**. A PR-#303 feasibility diagnostic
measures its 675.4-MB full Q8_0 draft head at **3.153 ms (41.3% of a 7.639-ms
draft step)**, but even a free head projects only **0.964x AR** on the retained
suite; target verification and host draft outputs remain first. [`hot-head diagnostic`](results/2026-09-01-gfx1151-qwen38-flash-next-mtp-hot-head-feasibility.json).
<=1K image/video/PNG chat and
request-owned c2 blocking/SSE pass with zero teardown; packed c-aware speed,
remote media, multimodal SSE, and 128K+/262K inference are not claimed.
Evidence: [`gap`](results/2026-08-28-gfx1151-qwen38-flash-next-llamacpp-matched-baseline.json) · [`MoE graph`](results/2026-08-29-gfx1151-qwen38-flash-next-exact-moe-graph-decode.json) · [`production`](results/2026-08-29-gfx1151-qwen38-flash-next-moe27-q8-32-production.json) · [`chunk512`](results/2026-08-29-gfx1151-qwen38-flash-next-prefill-chunk512.json) · [`Q8 MMQ`](results/2026-08-29-gfx1151-qwen38-flash-next-q8-mmq-prefill-production.json) · [`Q5_1 MMQ`](results/2026-08-29-gfx1151-qwen38-flash-next-q5-1-mmq-suffix32-production.json) · [`Q4_K MMQ`](results/2026-08-29-gfx1151-qwen38-flash-next-q4-k-mmq-suffix35-production.json) · [`MMQ+DP4A stack`](results/2026-08-29-gfx1151-qwen38-flash-next-production-mmq-prefill-dp4a43-stack.json) · [`profile manifest`](results/2026-08-29-gfx1151-qwen38-flash-next-production-mmq-profile-manifest.json) · [`peer GDN`](results/2026-08-29-gfx1151-qwen38-flash-next-production-gdn-peer35.json) · [`final campaign`](results/2026-08-29-gfx1151-qwen38-flash-next-prefill-mmq-campaign-final.json) · [`master re-baseline`](results/2026-08-29-gfx1151-qwen38-flash-next-llamacpp-master-rebaseline.json) · [`WMMA MoE27`](results/2026-08-29-gfx1151-qwen38-flash-next-wmma-moe27-production.json) · [`iu8 gate35`](results/2026-08-30-gfx1151-qwen38-flash-next-iu8-wmma-gate35-production.json) · [`GDN colwarps27`](results/2026-08-30-gfx1151-qwen38-flash-next-gdn-colwarps27-production.json) · [`QSA flash (key-parallel 35-47)`](results/2026-08-30-gfx1151-qwen38-flash-next-qsa-flash31-production.json) · [`fresh full profile`](results/2026-08-30-gfx1151-qwen38-flash-next-fresh-full-profile.json) · [`invalid GDN decode correction`](results/2026-08-30-gfx1151-qwen38-flash-next-gdn-colwarps-decode-all.json).

<!-- moved from benchmarks/README.md: ## Current Qwen3.6-35B quantization quality -->
Current package decisions are compactly separated by execution profile:

- Packed PARO retains exact SiLU+down-rotation (**1.371x leaf, 69 fewer c8/L4
  launches**) with neutral aggregate wall; unsafe math is rejected.
- ZBook strict c1 retains the exact cooperative router (**30.438 -> 33.219
  tok/s, 18/18 wins**). Physical c4/c8 retain exact Q8T16 rowtiling while c2
  remains direct.
- The combined c1/cN package is exact over **1,050/1,050 rows** and remains the
  implementation default, but is not a public `production` profile: the
  60-second server soak completed 87/120 requests and rejected 33 as overloaded.

<!-- moved from benchmarks/README.md: ### Radeon Pro W7900: Qwen3.6-35B-A3B -->
PARO leads short-context generation and memory; GGUF leads prefill from 1K and
128K generation. IDs, variance gates, and clean provenance pass. Evidence:
[`PARO sweep`](results/2026-08-23-w7900-current-default-hipengine-paro-packed-5run.json), [`GGUF sweep`](results/2026-08-23-w7900-current-default-hipengine-gguf-q4km-5run.json).

<!-- moved from benchmarks/README.md: ### Radeon Pro W7900: Qwen3.6-27B Dense GGUF -->
All nine IDs are stable/finite; prefill/decode CV is at most 0.733%/0.475%, and
the ten-prompt gate is exact. Qwen3.8 W7900 detail is in the direct engine
c1-c8 table above.

<!-- moved from benchmarks/README.md: ### Laguna S 2.1 -->
### Laguna S 2.1

| Platform / format | Workload | Prefill | Decode | Evidence |
| --- | --- | ---: | ---: | --- |
| W7900 / `UD-Q2_K_XL` | 4096 prompt, prefill only | **440.893 tok/s** | — | [`H8B production`](results/2026-08-03-gfx1100-laguna-q2-xl-scoped-activation-pack-reuse-production.json) |
| Radeon 8060S / `Q4_K_M` | 512/128 | **654.249 tok/s** | **23.221 tok/s** | [`prefill production`](results/2026-07-27-gfx1151-laguna-attention-packed-query-producer-candidate.json), [`decode production`](results/2026-08-01-gfx1151-laguna-registry-resolution-cache-retained.json) |

The W7900 Laguna decode campaign and rejected H7/H8 ladders are implementation
history, not scoreboard content; follow the production artifact, changelog, and
[`docs/archive/LAGUNA-PARITY-STATUS.md`](../docs/archive/LAGUNA-PARITY-STATUS.md).

<!-- moved from benchmarks/README.md: ### W7900 Qwen3.6-35B-A3B GGUF `UD-Q4_K_M` -->
Direct c1 uses HIP graph; the admitted c2/c4/c8 rows use the exact scoped PM4
transport. Server c9/c13 are declared grouped execution, not native widths.
All 189 server request rows and 24,192 generated IDs pass the exact gate.
Evidence: [`context-scoped C8 server refresh`](results/2026-08-08-gfx1100-context-scoped-c8-server-refresh.json).

Two exact width-8 owners joined it on 2026-09-05, each measured here at 512/128
against the route before it: a Q8T16 pair rowtile (+2.51%) and a Q4 pair-reuse
owner (+4.97%), both in [`CHANGELOG.md`](CHANGELOG.md). The table above predates
them.

<!-- moved from benchmarks/README.md: ## Maple-Preview retained backend comparison -->
## Maple-Preview retained backend comparison

These are same-model retained rows, but CUDA and HIP run on different hardware.

| Platform | Workload | Current throughput | Exactness / scope | Artifact |
| --- | --- | ---: | --- | --- |
| Radeon 8060S | Native prefill 128/320/512 | **750.854 / 741.890 / 754.458 tok/s** | 18/18 states, 90/90 positions, KL 0 | [`P4`](results/2026-08-08-gfx1151-maple-p4-long-prefill-public-batch-retained.json) |
| Radeon 8060S | c1 natural+heldout continuation | **153.201 tok/s** | 18 prompts, 1,152 timing pairs, exact state/head | [`D0`](results/2026-08-08-gfx1151-maple-d0-selector-snapshot-retained.json) |
| RTX PRO 6000 Blackwell | Native prefill 128/320/512 | **1953.820 / 1852.124 / 1917.492 tok/s** | 18/18 states, 90/90 positions, KL 0 | [`CUDA prefill`](results/2026-08-08-cuda-sm120a-maple-native-prefill-retained.json) |
| RTX PRO 6000 Blackwell | c1 natural+heldout continuation | **402.361 tok/s** | 1,152/1,152 paired wins; 1,296/1,296 positions exact | [`CUDA split-K`](results/2026-08-09-cuda-sm120a-maple-splitk-global-decode-retained.json) |

CUDA resident batching and serving are not claimed by these c1 rows.

## Moved from the compact scoreboard (2026-10-03)

`benchmarks/README.md` is the compact current-row scoreboard. This section
holds implementation-journal and optimization-narrative material that was in
it and is not a current row: the Gemma 4 26B-A4B `UD-Q4_K_XL` prefill-kernel
history and the YuE2 3B stage-by-stage optimization journal. Text is verbatim,
and artifact links resolve from this directory exactly as they did in the
scoreboard.

<!-- moved from benchmarks/README.md: ### Radeon 8060S: Gemma 4 26B-A4B `UD-Q4_K_XL` -->
### Radeon 8060S: Gemma 4 26B-A4B `UD-Q4_K_XL`

Dense T16 Q8 WMMA prefill recomputes non-finite accumulator elements in FP32
from the original activation, so oversized GeGLU inputs do not require disabling
the dense down-projection fast path. A same-residency 512–4096 prompt diagnostic
with eight output tokens measured median prefill changes of -0.46% to +0.75%
against the pre-repair WMMA library, with identical generated tokens and uncapped
logits at the checked teacher positions. This is a correctness-repair check,
not a replacement for the 512/128 topline below. See the
[range-repair diagnostic](results/2026-09-29-gemma4-dense-range-repair.json).

Prefill runs the routed experts through int8 MMQ routes. The fused gate/up
projection and the down projection each pack the block's activations to Q8_1
blocks and contract them with `dp4a`, reading an expert's weight row once per
pass and reusing it across that expert's rows. Every layer takes both routes:
they match the model's mixed quantization against the shapes they declare — 29
layers of `Q4_K` gate/up with `Q5_1` down, and layer 29 of `Q5_K` with `Q8_0` —
so the layer whose quantization differs from its siblings is routed by the same
rule as the rest rather than falling to a slower fallback.

| Workload | Prefill | Decode | Public wall |
| --- | ---: | ---: | ---: |
| 512/128 | **1242 tok/s** | 28.92 tok/s | **4.38 s** |

Both arms of that row were measured in one session with only the Q4_K gate/up
leaf's source file, its wrapper, its route and its loader repack differing:
**1147 to 1242 tok/s prefill, 28.374 to 28.924 tok/s decode, 4.86 to 4.38 s
public wall**, path parity true in both. The leaf itself goes **4.087 to 2.987 ms
per call at 512 tokens and 4.170 to 3.0723 at 4096**, 29 and 232 calls
respectively, and the output is bit-identical.

The leaf reads its weight tile through LDS now. The tile is repacked K-major, a
pure permutation that puts the byte for (byte column `p`, K value `k`) at
`p * 16 + (k % 16)` inside its 128-byte K tile, so the sixteen K values one lane
needs for its byte column become one contiguous 16-byte block. Each sub-block's
512 staged bytes are copied by one coalesced 128-bit load per lane and read back
as one 128-bit LDS load per weight fragment, replacing sixteen scalar global byte
loads. Reading the same fragment straight from global memory instead is **1.98x
slower**: one load per fragment leaves the compiler nothing to batch, so it keeps
more fragments in flight to hide L2 latency and asks for 256 VGPRs -- the ISA
maximum -- with 202 spilled instructions, against the row-major decode's 175
VGPRs and no spill. The LDS read is short-latency enough not to need batching,
and the budget lands at **172 VGPRs with no spill and 99.2 instructions per
WMMA** against the row-major decode's 124.4.

An earlier published row for this workload was 121.90 tok/s prefill, 21.14
tok/s decode and a 10.240 s wall. The intervening work was the int8 MMQ expert
routes becoming the default, the Q5_1 down projection's inner-loop memory
traffic, layer 29 reaching its siblings' routes, prefill attention no longer
walking the columns its own causal mask zeroes, the Q4_K gate/up leaf's
per-(sub-block, k-tile, half) bookkeeping moving out of its K loop, and now that
leaf reading its tile through LDS. Prefill-only
kernel time at 512 tokens divides into the routed experts at 46.8%, the dense
projections and lm head at 26.9%, and attention at 19.2%. At 2048 tokens
attention is 46.2% and the expert block 31.1%, so attention is the only term
that grows with prompt length and past the sliding window it becomes the largest
single one.

The projection kernels are fetch-bound, not weight-bound: with the weight reuse
in place the two expert projections were still 68% of prefill kernel time while
moving only ~4 GB/s of weight bytes, and isolating the shipped kernel's parts put
30 ms of 49 ms in the Q4_K dequant and 21 ms in the activation-side multiply.
Staging the expert's activation rows in shared memory and hoisting each column's
`d*scale` / `dmin*min` pairs into shared memory per 32-element sub-block is an
exact rewrite of the same expressions, so it is **2.07x** on that kernel with 0
of 5,767,168 bf16 outputs differing. The T16 gate/up WMMA leaf is a different
route to the same projection, and it gains **1.294x** on its own fixture and
**1.200x** in situ by hoisting its per-(sub-block, k-tile, half) bookkeeping out
of the K loop and dropping a column-validity predicate that no stored column
could observe. That is also bit-identical, 0 of 5,767,168 outputs differing, and
it is what the +7.0% row above measures.

Routing the `Q4_K` gate/up through the row-batched WMMA prefill instead exceeds
the production `kl_max` limit at 0.167959 on 2 of 1023 teacher-forced rows (both
rows keep their top-1 token; the divergence is a compressed tail), so it is not
shipped. Evidence:
[public-path row](results/2026-09-28-gemma4-q5-1-down-mmq-load-width-accepted.json);
[prefill census](results/2026-09-28-gemma4-gfx1151-prefill-census-layer29-closed.json);
[`Q5_1` down reuse](results/2026-09-27-gemma4-moe-prefill-grouped-accepted.json);
[`Q4_K` gate/up reuse](results/2026-09-27-gemma4-moe-prefill-q4k-grouped-accepted.json);
[`Q4_K` staged fetch](results/2026-09-27-gemma4-moe-prefill-q4k-staged-accepted.json);
[`Q4_K` gate/up T16 leaf](results/2026-09-29-gemma4-t16-gate-up-leaf-invariant-hoist.json);
[`WMMA row-slice rejection`](results/2026-09-27-gemma4-moe-prefill-wmma-rowslice-rejected.json).

<!-- moved from benchmarks/README.md: ### Radeon 8060S: YuE2 3B AR replay -->
### Radeon 8060S: YuE2 3B AR replay

The autoregressive stage of the pinned `m-a-p/YuE2-3B` checkpoint over the frozen
18-case replay matrix: 128/512/2048-token prefixes, CFG on and off, unequal-prefix
branches, scored against the pinned upstream oracle on the same host. Pooled over
112 recorded full-vocabulary rows and 576 decode-step rows. `Prefill total` is the
wall time to prefill all 18 prefixes, so it includes every case's 4-10 rows.

| Prefill route | Mean KL | Max KL | Top-1 | Top-8 recall | Prefill total | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `strict` (row-by-row) | 1.43e-3 | 3.27e-2 | **95.83%** | 95.88% | 522.5 s | [`strict replay`](results/yue2_ar_replay_strict_20260916.json) |
| `hipblaslt` (batched, default) | **1.16e-3** | **7.10e-3** | 95.49% | **95.88%** | **77.6 s** | [`batched replay`](results/yue2_m7_gemm_algorithm_20260917.json) |

Re-running the batched route after the paired-branch lm head landed
(`dense_gemv_bf16_f32_out_rowtile2` plus the runtime's paired `logits`) reproduces
these numbers: pooled mean KL 1.1579e-3 over the same 576 rows and 18 cases, top-8
recall 0.9588, status pass, and a `--repeat 1` run whose aggregate is byte-identical
([`paired head`](results/yue2_ar_replay_paired_head_20260917.json),
[`repeat`](results/yue2_ar_replay_paired_head_repeat_20260917.json)). That change is
bit-identical per row to the single-row head, so the replay matrix is expected to be
unchanged and is; the session-level validation is in the greedy session gate below.

Both routes replay the first case bit-for-bit after all 18 cases have run on the
same runtime, and both stay inside the broad floor (mean KL ≤ 0.05, top-1 ≥ 90%).
The batched route selects its hipBLASLt algorithm by measured index rather than by
hipBLASLt's own first entry (`scripts/hipblaslt_algo_scan.py`); that choice took
its pooled mean KL from 2.11e-3 to 1.16e-3, its worst case's max KL from 9.10e-2
(`abc-nocfg-L128-s5678`, 5 rows) to 7.10e-3, and its prefill total from 91.3 s to
77.6 s, at a top-1 of 95.49% against the strict route's 95.83%. The strict arm was
not re-run in the session that measured the 77.6 s, so only the batched route's
own 91.3 s → 77.6 s is a same-protocol pair; the earlier 522.5 s → 91.3 s pair came
from one session and is why the strict route's absolute wall time should be read as
a band rather than a fixed figure.

### Radeon 8060S: YuE2 3B greedy session gate

The torch-free staged session (`Yue2ArSession`) generating freely at temperature
zero from the pinned `m-a-p/YuE2-3B` checkpoint, against the pinned upstream
oracle's own greedy trajectories on the same host. `Prefix` is the assembled
positive-branch prefix checked against the reference's own ABC IDs, so a
trajectory divergence cannot be read as a prompt-assembly bug. `Forced` is the
per-step greedy agreement when the runtime is driven along the reference's
tokens, so both sides score the same context at every step; `Free` is the
unassisted trajectory's first divergence from the reference, and the semantic
phase is budget-truncated in every case.

| Case | Prefix | ABC forced | Semantic forced | Free first divergence | Truncation (ABC / semantic) | Evidence |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `english-melody-s1234` | identical | 99.7% | 97.1% | 27 | natural / budget | [`session gate`](results/yue2_session_gate_paired_head_20260917.json) |
| `english-full-s1234` | identical | 99.1% | 98.2% | 2 | natural / budget | [`session gate`](results/yue2_session_gate_paired_head_20260917.json) |
| `mandarin-off-s1234` | identical | no ABC stage | 96.7% | 23 | no ABC stage / budget | [`session gate`](results/yue2_session_gate_paired_head_20260917.json) |

Teacher-forced agreement is at least 96.7% on every phase of every case; the symbolic ABC phases agree on 99.7% and 99.1% of steps. Every recorded mismatch sits on a near-tie: the first semantic mismatch is 1.2e-01 / 1.2e-01 / 6.2e-02 below my own top-1 score for melody / full / off, inside the BF16 logit noise the replay matrix above already quantifies (mean KL 1.2e-3, top-1 95.5%). The unassisted trajectories track the reference until their first flip and are chaotic afterwards, so the forced columns, not the free agreement rates, carry the fidelity claim. Free comparison is context-aligned only where the ABC stage itself matched (`english-melody-s1234`) or is absent (`mandarin-off-s1234`); `english-full-s1234` diverged during ABC planning, so its free semantic row compares continuations of different prefixes and is diagnostic only. Unassisted wall clock: `melody` 34.8 s, `full` 36.7 s, `off` 29.0 s.

These numbers are the post-M7 state. The `english-melody-s1234` ABC phase was 100.0% and `mandarin-off-s1234` semantic was 96.1% before the hipBLASLt algorithm-selection and attention changes landed; every case then moved to the values above, which is recorded as the `session_gate_after_change` block of [`the M7 artifact`](results/yue2_m7_gemm_algorithm_20260917.json). Re-running the gate after the paired-branch lm head landed reproduced those post-M7 values exactly (99.7% / 99.1% ABC, 98.2% / 97.1% / 96.7% semantic), so that change is invisible at the session level.

The paired-branch head itself is validated on the session loop rather than on the gate alone: [`pairing validation`](results/yue2_ar_pairing_validation_20260917.json) drives `generate_tokens` at temperature 1.0 on two cases with a serial-head subclass as the control and compares the emitted tokens, the RNG state, the CFG score rows, the sampler's masked score row and the softmax distribution. All agree exactly (logit max abs 0.0, distribution KL 0.0, identical top-1, identical RNG state), and a lifecycle pass that runs case A, then case B, then case A again in one process with a `runtime.reset()` between reproduces each case's tokens exactly.

### Radeon 8060S: YuE2 3B acoustic flow-matching solver

The torch-free NAR runtime's midpoint ODE solve against the pinned upstream
reference on the same host, on a recorded 34-row / 545-token-AR chunk with a
4-step schedule. `Forced` evaluates the native velocity at each *recorded*
state, which isolates a velocity defect from a trajectory defect; the end-to-end
row runs the native solver from the recorded noise and compares its own latents.
Every row is relative L2 against the reference, whose final latent norm is
72.743.

| Quantity | rel_l2 | cosine | max abs | Evidence |
| --- | ---: | ---: | ---: | --- |
| Forced velocity, step 0 (`t=1.0`) | 0.01327 | 0.999912 | 0.0859 | [`NAR gate`](results/yue2_nar_gate_20260916.json) |
| Forced velocity, step 1 (`t=0.75`) | 0.01495 | 0.999888 | 0.0625 | [`NAR gate`](results/yue2_nar_gate_20260916.json) |
| Forced velocity, step 2 (`t=0.5`) | 0.01892 | 0.999821 | 0.1218 | [`NAR gate`](results/yue2_nar_gate_20260916.json) |
| Forced velocity, step 3 (`t=0.25`) | 0.01221 | 0.999926 | 0.0781 | [`NAR gate`](results/yue2_nar_gate_20260916.json) |
| 4-step solve, final latents | **0.01225** | **0.999926** | 0.0781 | [`NAR gate`](results/yue2_nar_gate_20260916.json) |

The solver is the reference's own scheme: `mid = state - v(state, t) * h/2`, then
`state = state - v(mid, t - h/2) * h`, with each update rounded through BF16
exactly as the reference does. The 1.2% residual is BF16 rounding noise, not
structural drift - 16.2% of the produced latent entries are BF16-identical to
the reference and the produced norm is 72.855 against 72.743. Condition 1.00 s
and forced-velocity plus solve 0.80 s on this chunk.

Two further recorded cases cover the rest of the solver's contract. A song that
crosses a real chunk boundary (96 frames at a reduced chunking context, so the
chunks are 26 / 26 / 26 / 18 frames) and a restricted-visibility case
(`nar_cond_end = 128`, where the NAR sees only the first 128 AR keys):

| Case | Solved latents rel_l2 | cosine | Worst forced velocity | Evidence |
| --- | ---: | ---: | ---: | --- |
| `nar_cond_end = 128` | 0.00885 | 0.999962 | 0.01443 | [`cond_end gate`](results/yue2_nar_gate_condend_20260916.json) |
| Multi-chunk, chunk 0 (26 frames) | 0.00878 | 0.999964 | 0.02141 | [`multi-chunk gate`](results/yue2_nar_gate_multichunk_20260916.json) |
| Multi-chunk, chunk 1 (26 frames) | 0.01026 | 0.999948 | 0.02141 | [`multi-chunk gate`](results/yue2_nar_gate_multichunk_20260916.json) |
| Multi-chunk, chunk 2 (26 frames) | 0.00876 | 0.999963 | 0.02141 | [`multi-chunk gate`](results/yue2_nar_gate_multichunk_20260916.json) |
| Multi-chunk, chunk 3 (18 frames) | 0.01071 | 0.999944 | 0.02141 | [`multi-chunk gate`](results/yue2_nar_gate_multichunk_20260916.json) |

These cases are why the gate exists: they exposed two defects that the single
release chunk could not. The solver's midpoint buffer was only partially
re-initialized, so a chunk shorter than the one before it evaluated its midpoint
against stale boundary rows (0.16667 before the fix, 0.01071 after), and the
hipBLASLt problem cache was built only for the largest chunk's tile, so a shorter
later chunk launched an unprepared row count. Both are fixed and both cases pass
every chunk.

### Radeon 8060S: YuE2 3B VAE decoder

The torch-free FP32 Oobleck decoder against the pinned upstream reference on the
same host. Weight normalization is folded once at load time; the conv,
transposed-conv and SnakeBeta kernels accumulate in FP32 with the reference's own
loop order. Error is measured against the reference waveform, whose own tiled and
full decodes already differ by 1.33e-06 - so these figures sit at the reference's
own FP32 noise floor rather than at a modelling difference.

| Case | Samples | max abs | rel L2 | Peak | Full decode | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 3-frame latent | 5 696 | 1.27e-06 | 1.99e-06 | 0.483541 | 0.04 s | [`VAE gate`](results/yue2_vae_gate_20260916.json) |
| 64-frame latent | 122 816 | 2.99e-06 | 1.88e-06 | 0.991600 | 0.68 s | [`VAE gate`](results/yue2_vae_gate_20260916.json) |
| 64-frame latent, tiled 16/16 | 122 816 | 2.79e-06 | - | - | 1.51 s | [`VAE gate`](results/yue2_vae_gate_20260916.json) |

Tiling is exact rather than approximate: with a 16-frame core and 16 frames of
halo the tiled waveform is **bit-identical** to the same runtime's full decode,
and it matches the reference's own tiled output to 2.79e-06. There is no
crossfade, no boundary smoothing, and no zero padding of the final audio; the
last tile's crop is shorter than its own output because the natural length is
`1920 * frames - 64`. The decoder's own dependency interval gives a required halo
of 12 frames for a 16-frame core, which the gate asserts against the recorded
value. Tiled decoding is slower than the full decode here (1.51 s vs 0.68 s at
64 frames) because every tile re-decodes its halo context; its purpose is
bounding device residency, not wall clock.

### Radeon 8060S: YuE2 3B end-to-end product path

The complete staged pipeline - AR plan and semantic decode, the acoustic
flow-matching solve, and the FP32 Oobleck decode - driven through the registered
`yue2` model plugin with no torch in the process. Each committed case fixture
stores the reference pipeline's own assembled prefix and semantic codes, so the
gate replays the reference's exact conditioning and checks the product path
against the audio the reference produced for it: every case reproduces the
recorded latent frame count and the recorded sample count exactly.

| Case | Latent frames | Samples | Peak | Replay |
| --- | ---: | ---: | ---: | ---: |
| `english-full-s1234` | 1,871 | 3,592,256 | 0.9246 | 301.8 s |
| `english-full-s5678` | 1,704 | 3,271,616 | 1.0354 | 252.8 s |
| `english-melody-s1234` | 2,061 | 3,957,056 | 1.0009 | 356.8 s |
| `english-melody-s5678` | 1,499 | 2,878,016 | 0.8217 | 202.9 s |
| `english-off-s1234` | 1,517 | 2,912,576 | 0.9596 | 188.9 s |
| `english-off-s5678` | 2,192 | 4,208,576 | 1.0196 | 370.4 s |
| `mandarin-full-s1234` | 1,920 | 3,686,336 | 0.9781 | 356.0 s |
| `mandarin-full-s5678` | 1,692 | 3,248,576 | 0.8506 | 287.7 s |
| `mandarin-melody-s1234` | 1,807 | 3,469,376 | 0.8589 | 307.3 s |
| `mandarin-melody-s5678` | 1,943 | 3,730,496 | 0.8815 | 354.0 s |
| `mandarin-off-s1234` | 1,297 | 2,490,176 | 0.9463 | 148.4 s |
| `mandarin-off-s5678` | 1,497 | 2,874,176 | 0.7696 | 193.2 s |

Across all twelve cases that is **21,000 latent frames** and **40,319,232
samples** of audio, all finite and all non-silent, at 4 ODE steps rather than the
product's 32 (the replay takes 55 min, from
148 s for the shortest case to 370 s for
the longest; the reference's own recorded runs take 150-370 s per case). Solver
arithmetic parity is the M4 gate's claim, so step count does not affect what this
one measures. Replaying `english-full-s1234` twice gives **bit-identical**
latents. The per-case replay times in the table are the figures this gate produced
at the revision that established the frame and sample counts; the same twelve cases
at 2 ODE steps replay in **527.4 s** in total with the attention and projection work
that followed.

Measured against the reference's own recorded runs on the same host, per stage,
across all twelve cases at 2 ODE steps:

| Stage | hipEngine | Reference | Ratio |
| --- | ---: | ---: | ---: |
| FP32 Oobleck decode | 331.76 s | 2 049.23 s | **6.18x faster** |
| Acoustic solver, raw | 126.92 s | 537.52 s | 2.81x faster (fewer steps) |
| Acoustic solver, per ODE step | 63.46 s | 16.80 s | **3.78x slower** |

Both rows above compare against the reference's *recorded product* runs, and the
decode row is not a decode comparison: on this host the reference's first decode in a
process costs 8x its steady state (163.1 s against 19.6 s for the same 1 297 frames),
and its recorded product decode carries that first-use cost plus a per-request decoder
transfer. The matched comparison is in "YuE2 3B stage-by-stage matched timing" below.
The solver row is not like for like either, because the reference always solves at its
own 32 steps; only the per-step row is matched, and that row was **26.29x** before the
attention and projection work described in the next section, **5.79x** after the scalar
attention work, and **3.78x** now. `scripts/yue2_reference_comparison.py` produces both
tables. Evidence:
[`comparison`](results/yue2_reference_comparison_geometry_20260917.json),
[`previous geometry`](results/yue2_reference_comparison_wmma_20260917.json),
[`scalar attention`](results/yue2_reference_comparison_20260917.json),
[`pre-fix comparison`](results/yue2_reference_comparison_pre_attention_fix_20260917.json).

A separate live run exercises the whole session rather than recorded
conditioning: a greedy request plans and decodes 96 semantic
tokens, solves them to 96 latent frames and decodes
3.84 s of audio in 16.4 s. Running it
twice returns identical latent and audio identities. `torch` is not imported by
either run; the gate fails if it ever is. `scripts/yue2_e2e_gate.py` is the
reproducing command. Evidence:
[`e2e replay`](results/yue2_e2e_gate_20260916.json),
[`e2e live`](results/yue2_e2e_live_gate_20260916.json).

The stage comparison above replays recorded conditioning, so it never times the AR
stage. `scripts/yue2_case_timing.py` drives one recorded case through the complete
product path at the product's 32 ODE steps - plan, semantic decode, solve, decode -
and prints each stage against the reference's own recorded timing for that request
(`mandarin-off-s1234`). Per unit of work, which is the like-for-like reading:

| Stage | hipEngine | Reference | Ratio |
| --- | ---: | ---: | ---: |
| AR semantic decode | 57.3 ms per token | 31.3 ms per token | **1.83x slower** |
| Acoustic solver, 32 steps | 22.3 ms per frame | 21.1 ms per frame | 1.06x slower |
| FP32 Oobleck decode | 16.3 ms per frame | 53.3 ms per frame | **3.27x faster** |

Those are medians of three runs at current HEAD. The harness caps the semantic phase at
the reference recording's own token count, so both sides now do the same work: 1 298
frames against the reference's 1 297, and 51.92 s of audio against 51.88 s. The wall
clocks are therefore comparable for the first time, and they say the product path is
**ahead**:

| Whole path, identical request and work | Elapsed | Audio | RTF |
| --- | ---: | ---: | ---: |
| hipEngine at current HEAD (median of 3) | 124.54 s | 51.92 s | **2.40** |
| hipEngine with the pre-change AR paths (median of 3) | 155.22 s | 51.92 s | 2.99 |
| torch reference, pinned product run | 137.80 s | 51.88 s | 2.66 |
| torch reference, fresh product runs on this host | 235.60-260.19 s | 51.88 s | 4.54-5.02 |

The two hipEngine arms differ only in the AR paths, and every run of both arms produced
the same 1 298 tokens, the same 2 492 096 samples and the same PCG64 state digest. The
paired elapsed ratio is 1.236 (range 1.213-1.246 over the three pairs), so the AR change
is worth **19% of whole-path time**; the AR stage itself went from 79.2 to 57.3 ms per
token, a paired ratio of 1.380. The NAR and VAE rows move together across the three
repetitions in both arms (about +20% and +10% over the session), which is machine drift,
not an arm effect - the arms track each other, so the paired ratios are the stable
quantity and the absolute seconds are not.

The reference's own product path is not reproducible here. Two fresh runs today take
235.60 s and 260.19 s against its pinned 137.80 s, and the entire difference is its VAE
stage: 170.09 s and 186.35 s against the pinned 69.09 s, while its AR (41.96 and 43.55 s
against 40.60 s) and NAR (20.16 and 26.76 s against 27.32 s) agree within noise. Its warm
tiled decode of these same latents is 20.15 s, measured in the same session as everything
else above, so even its pinned product run pays 3.5x its own warm decoder and today's runs
pay 8.5x. That is its per-request decoder handling rather than the machine. All three
reference rows are reported as measured, and the pinned one is what the per-stage table
compares against, because its stages are the ones its recorded timings describe.

So the product path is ahead of the reference in both states - 124.54 s against 137.80 s
pinned, and against 235.60-260.19 s today - for a reason that is worth stating precisely:
this runtime's decoder stays warm and pays 16.3 ms per frame, while the reference's
re-does per-request decoder setup. Its steady-state stages are still the faster ones, which
is why the matched table above is the implementation comparison and this table is the
product one.

The AR row is the entire remaining gap, and the stage is 60% of our elapsed time. A
fixed-token comparison of the two AR decode paths pins it down, with both sides driving
the same recorded trajectory for the same 1 297 steps over the same 98-token positive and
12-token negative prefixes and the same two CFG branches, timed alternately in one
session (`scripts/yue2_ar_matched_timing.py`, `scripts/yue2_reference_ar_timing.py`):
**54.94 ms per decode step against 30.88**, so the reference is **1.78x faster** on
matched work. Sampling is excluded there by design, because the token is recorded.

The cause is traffic, and it is now measured on both sides. A branch reads ~3.575 GB per
step, of which 2.819 GB is the 28 layers of q/k/v/o/gate/up/down and 756 MB the output
head, from the checkpoint's own tensor sizes. This path forwards the two CFG branches
separately, so it reads the layers twice, and it now reads only the semantic phase's
window of the head (134 MB rather than 756 MB): **5.77 GB per token at 57.3 ms, about
101 GB/s**. The reference batches both branches into one forward per step
(`GraphAR(model, [prefix, negative], ...)` in its `yue2/sampling.py`), so it reads the
layers once: **3.58 GB per token at 30.9 ms, about 116 GB/s**. The two rates are within
15% of each other, so the stage is not at a bandwidth ceiling - this host's LPDDR5X peak
is ~256 GB/s - and what separates them is that we move 1.6x the bytes. Removing the
duplicated branch traffic would put the same rate at ~2.95 GB per token, or about 29 ms
- the reference's own step - but that is a projection from measured traffic, not a
measurement. Two-row kernels are the route: the head already has one
(`dense_gemv_bf16_f32_out_rowtile2`, 112 GB/s to 199 GB/s at the production shape), and
the layer GEMVs are the same family, documented at 20-28% of peak on this host
(`scripts/gguf_q8_0_dense_bw_microbench.py`).

Host sampling is the smaller lever and it is now small: **7.67 ms per token over the
full row against 0.71 ms windowed** (`scripts/yue2_ar_sampling_cost.py`, CPU-only,
single-threaded, 30 medians per call; the window is `semantic`'s 32 769 rows of 184 704,
and the windowed arm is what the loop runs). The full-row figure is 2.60 ms of CFG
combine, 3.89 ms of repetition penalty plus top-k/top-p, 0.22 ms of softmax and 0.94 ms
of the categorical draw. So the product's 57.3 ms per token is model work plus about a
millisecond of sampling, and the step itself is the lever - not the sampler.
Evidence: [`matched AR timing`](results/yue2_ar_matched_timing_20260917.json),
[`AR sampling cost`](results/yue2_ar_sampling_cost_20260917.json),
[`product case timing`](results/yue2_product_case_timing_20260917.json).

### Radeon 8060S: YuE2 3B stage-by-stage matched timing

Every earlier stage comparison in this file put one side's warm measurement against the
other side's recorded product run, which mixes in per-request overheads and, for the
decoder, an 8x first-use cost. These three harnesses give both sides identical inputs
and compare steady-state passes, timed alternately in one session on
`mandarin-off-s1234` at the product's 32 ODE steps:

| Stage | Inputs shared | hipEngine | torch reference | Reading |
| --- | --- | ---: | ---: | --- |
| AR decode, 1 297 steps | recorded token trajectory, both prefixes, 2 CFG branches | 54.94 ms/step | 30.88 ms/step | **reference 1.78x faster** |
| Acoustic solver, 32 steps | prefix, codes, seed and the reference's own noise | 27.35 s | 21.81 s | **reference 1.25x faster** |
| FP32 Oobleck decode, 1 297 frames | the case's recorded latents, tiled 1024/16 on both sides | 20.08 s | 20.15 s | reference 1.00x faster (level) |

Every row above is a same-session re-measurement of both sides at current HEAD, on
`mandarin-off-s1234` at the product's 32 ODE steps. The AR row is the fixed-token replay:
both sides drive the same recorded trajectory, so sampling is excluded by design (the
token is recorded) and the number is model work only. The replay uses the full-vocabulary
head, which is what the reference's own rows are, so the windowed head and the
window-relative sampler do not appear in it; the product loop below is where they show up.

The AR step was 58.30 ms/step before the paired-branch head (see the next section): the lm
head runs once for both branches through a two-row F32-output GEMV, which is bit-identical
per row, leaves the run's trajectory digest unchanged, and took the step to 54.88, against
54.94 on the re-measurement above.

Each harness refuses to report when the two sides did not run the same work: the AR
harness compares prefix, negative-prefix and trajectory digests, and the solver harness
compares the initial-noise digest after being handed the reference's own whole-song
draw (the two implementations' seeded draws differ by design, and the first version of
this comparison silently compared two different trajectories). The solver's latent norm
is 287.400 against 287.113 on that shared noise, which is the arithmetic-parity
cross-check the M4 gate makes on recorded fixtures. Our tiled decode is bit-identical to
our own full decode (max abs 0.0) while the reference's differ by 1.4e-06, its own FP32
noise floor.

So on matched, steady-state work this runtime is behind on two stages and level on the
third. What the product path does differently is overhead: the reference moves its
decoder off the device after every request and back on for the next one, and its
recorded product decode of these same latents is 69.09 s against its own warm 19.60 s,
while this runtime pays about 8 ms per token of host sampling that the reference does
with device ops. Evidence:
[`matched AR timing`](results/yue2_ar_matched_timing_20260917.json),
[`matched solver timing`](results/yue2_nar_matched_timing_20260917.json),
[`matched decoder timing`](results/yue2_vae_matched_timing_20260917.json).

### Radeon 8060S: YuE2 3B paired-branch projections

The AR decode runs two CFG branches over one set of weights, and the profile of a step is
79% projection GEMVs. The lm head alone streams 756 MB of BF16 weight per call, once per
branch. `dense_gemv_bf16_f32_out_rowtile2` puts two rows in one block so the weight is
issued once for both branches, keeping each row's K traversal and reduction order, which
makes a row bit-identical to the single-row kernel.

| Shape (in x out) | Serial, 2 calls | Two-row, 1 call | Speedup | Serial GB/s | Two-row GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| LM head 2048 x 184704 | 6.723 ms | **3.798 ms** | 1.77x | 112.5 | 199.2 |
| q 2048 x 2048 | 0.060 ms | 0.033 ms | 1.78x | 140.7 | 250.6 |
| o 2048 x 2048 | 0.054 ms | 0.031 ms | 1.77x | 154.3 | 272.7 |
| v 2048 x 1024 | 0.041 ms | 0.028 ms | 1.46x | 102.7 | 150.3 |
| k 2048 x 1024 | 0.028 ms | 0.022 ms | 1.30x | 149.0 | 193.1 |

Per-call latency with a synchronize per call, best of 30, after 5 warmups. In the runtime
only the head is paired so far, which is where the traffic is: the step goes from
**58.30 ms to 54.88 ms** (1.06x) on `mandarin-off-s1234` with the trajectory digest
unchanged at `6a308700b3b949ac`, so the paired head reproduces the serial head exactly.
Each branch keeps its own KV spans and its own positions (this case's positive prefix is
98 tokens against the negative branch's 12); only the weight read is shared. Evidence:
[`kernel A/B`](results/yue2_ar_rowtile_bench_20260917.json),
[`step timing`](results/yue2_ar_matched_timing_20260917.json),
gate `tests/test_unit_yue2_ar_gemv_rowtile2.py`.

### Radeon 8060S: YuE2 3B phase-windowed output head and sampler

`distribution` masks every row outside a phase's domain and the phase's end token to
`-inf` before any other arithmetic, so a phase can only ever select inside its own
window: 32 769 rows for `semantic` (the 32 768 codec tokens plus `MUSIC_END`, 17.7% of the
vocabulary) and 151 849 for `abc`. The head projects just that slice, and the sampler runs
in window coordinates, so mask, repetition penalty, top-k, top-p, softmax and the
draw all work over the window instead of the full vocabulary.

| Phase | Head, full 184 704 rows | Head, windowed | Speedup | Rows | Weight read |
| --- | ---: | ---: | ---: | ---: | ---: |
| `semantic` | 3.84 ms | **0.82 ms** | **4.68x** | 32 769 | 722 MiB → 128 MiB |
| `abc` | 4.13 ms | 3.44 ms | 1.20x | 151 849 | 722 MiB → 593 MiB |

Both head rows are medians of 15 interleaved pairs, with the two arms measured inside one
repetition and the order flipped each repetition; the paired ratio spans 4.41-5.01 for
`semantic` and 1.18-1.39 for `abc`. A separate interleaved run gave 4.53x and 1.20x.

| Sampler stage, `semantic` | Full row | Window | Speedup |
| --- | ---: | ---: | ---: |
| mask, penalty, top-k, top-p, softmax, draw | 5.86 ms | **0.43 ms** | **13.5x** |
| the same for `abc` (82.2% of the vocabulary) | 3.37 ms | 2.56 ms | 1.32x |

The production session loop with two-branch CFG, temperature 1.0, top-p 0.95, top-k 100,
repetition penalty 1.2 over a 50-token window on `mandarin-off-s1234`, three arms measured
inside one repetition with the order rotated, 5 repetitions per arm:

| Arm | ms/token | Saved vs baseline |
| --- | ---: | ---: |
| full head, full-row sampler | 61.11 | — |
| windowed head, full-row sampler | 55.14 | 5.97 ms (1.11x) |
| windowed head, windowed sampler | **43.80** | **17.32 ms (1.40x)** |

A second interleaved run measured the same comparison as 60.84 → 43.75 ms/token, 17.10 ms
saved, within 1.3% of the first. The saving exceeds the two head calls' own 6.0 ms because
the device-to-host row and the host-side conversion shrink from 739 KB to 131 KB per
branch as well. All 15 runs produced **identical tokens and an identical PCG64 state
digest**.

The windowed row is bit-identical to the full projection inside the window and `-inf`
outside it for both phases, and the windowed sampler returns bit-identical scores and
softmax probabilities to the full-row sampler, with the same top-1 and the same drawn
token, over 432 cases (both phases x 3 sampling settings x both arithmetic modes) on rows
recorded from the pinned reference. Windowed execution is covered by those checks and by
the session gate below; the replay matrix keeps using the unwindowed call, so it validates
that fallback and the paired head rather than the window itself. Evidence:
[`head window validation`](results/yue2_ar_head_window_20260917.json),
[`sampler window validation`](results/yue2_sampler_window_20260917.json),
[`session gate`](results/yue2_session_gate_windowed_sampler_20260917.json).

### Radeon 8060S: YuE2 3B NAR attention packing and projection selection

The NAR attention kernel walked the key/value cache once per (query row, query
head) pair, so a 1 299-frame song re-read 27.9 GB of K/V per call. Blocks now own
eight query rows (`YUE2_NAR_ROWS_PER_BLOCK`) and reuse every K and V element they
load across those rows; the K row and the query row are read eight and four
elements per instruction instead of one, which is what a lane owning one key had
been asking the L1 for 32 sectors at a time; and the V walk steps by pointer
instead of multiplying and branching per key. `rocprofv3 --pmc` on the previous
kernel measures why the packing mattered more than the traffic: 3.5e8 cycles
carried 3.7e9 VALU instructions at **19% occupancy**, so it was stalled rather
than bandwidth-bound, and the same run after the change reaches **93%**. The
projection path had a second, larger defect: both YuE2 runtimes took the first
hipBLASLt algorithm hipBLASLt returned, and that entry is 2.9-4.2× slower on these
shapes than the measured best, which the same wrapper already documented as its
fast heuristic. Both now select by measured index.

| Measurement | Before | After | Ratio |
| --- | ---: | ---: | ---: |
| `yue2_nar_attention_kernel`, 1 299 rows / 2 695 keys, per call | 177.22 ms | **19.33 ms** | **9.17x** |
| The same kernel, tile maximum vectorized (paired, same session) | 32.82 ms | **31.34 ms** | **1.05x** |
| The same kernel, softmax weights stored key-major (paired, same session) | 27.40 ms | **26.38 ms** | **1.04x** |
| The same kernel, dot-product row loop specialized and walks unrolled (paired) | 26.27 ms | **19.33 ms** | **1.36x** |
| `yue2_nar_attention_wmma_kernel`, same shape, per call | 20.1 ms | **3.85 ms** | **5.1x** |
| The same kernel, block widened to 384 threads and the key batch to 32 (paired) | 3.85 ms | **2.13 ms** | **1.84x** |
| NAR projections, one 2-step solve, 800 GEMMs | 3.89 s | **0.94 s** | **4.14x** |
| NAR solve of `mandarin-off-s1234`, 2 ODE steps | 27.76 s | **5.14 s** | **5.40x** |
| NAR solve of the same case, product 32 ODE steps | 443.4 s | **26.07 s** | **17.01x** |
| Full replay of the same case, 32 steps (solve + decode) | 465.9 s | **46.16 s** | **10.09x** |

All rows are gfx1151 (zbook) measurements. The kernel row is a median of six
batches of five calls; every replay row was run on the same host with the gate's
own JSON as the source, and the 32-step pair uses the protocol the reference's own
27.32 s figure was measured under, which puts the solver 16.2× behind the pinned
upstream before this work and **1.05× ahead** of it now. Eight rows per block is a
measured optimum: four rows lands at 22.53 ms, sixteen at 25.39 ms and thirty-two
at 88.50 ms, where shared-memory and register pressure take over.

Per-call times on this host drift about 10% between batches — the same kernel
source measures 27.4-28.5 ms in one batch and 32.0-33.4 ms in another — so the last
three rows are quoted as paired same-session ratios, alternating the two sources
within one batch. What they change: the per-tile maximum walked the tile's
shared-memory scores one float at a time, 128 requests per row in a single
dependent `fmax` chain, and it now reads four entries per instruction into four
independent accumulators; the softmax weights were stored row-major, so one key's
weights for eight rows cost eight index computations against the runtime block size
and eight shared-memory requests, and they are now stored key-major, eight
consecutive floats per key; and the row loop inside the dot product was rolled at 46
instructions per (row, eight dimensions) against eight multiply-adds, because its
bound is only known at run time — a full row set now takes an unrolled path, and
both accumulation walks carry running pointers and a 32-bit trip count. All three
changes are bit-exact — a maximum over a set is exact and order-independent for
finite scores, the sums still walk each row key-ascending, and the dot products keep
their order — and all three are confirmed against the recorded parent-bits fixture.
The third is the largest: it removes **38% of the kernel's instructions**
(12 581 to 7 816 per lane-tile, with vector ALU down 36%, scalar ALU 45% and global
loads 64%), measured with `rocprofv3 --pmc`, which is deterministic where the wall
clock is not.

What is left is a kernel-design change rather than more loop surgery. Profiling the
pinned upstream on the same case puts its own attention kernel at **4.14 s** for the
whole 32-step solve (1 792 calls at 2.31 ms, 12.4 TFLOP/s); this kernel's share is
about 39 s, so it is **9.4×** off a tensor-core flash attention. The scalar FP32
ceiling on 40 CUs is 25.6 TFLOP/s and this kernel keeps roughly a quarter of its
instructions as useful arithmetic after the softmax reductions, the weight exchange
and the loads, so even a perfect scalar kernel lands near 6 TFLOP/s — about 8.5 s
here. Closing the rest needs matrix cores, which is what the reference uses.

`yue2_nar_attention_wmma_kernel` is that tensor-core path: a second attention for the
production head geometry (16 query heads over 8 key/value heads at head_dim 128) with
f16 WMMA operands, f32 score accumulation, a 16-key tile per lane-half reduction, K
and V sharing one staged buffer, and an f16 output accumulator rescaled by the
online softmax — the same arithmetic class as the reference. Its fragment contracts
follow the in-tree Laguna flash attention, which preserves llama.cpp's
`fattn-mma-f16` design. It runs the production shape in **2.13 ms per call against
the scalar kernel's 19.0 ms (9.3×)**, faster than the reference's own 2.31 ms
dispatch, and takes the product's 32-step solve to **26.07 s against the reference's
27.32 s (1.05× faster)**. It changes arithmetic by design, so the scalar kernel stays
registered as the strict fallback behind `HIPENGINE_YUE2_NAR_ATTENTION=scalar` and
this variant is held to the production gates instead of the parent-bits fixture: all
three M4 solver gates pass (chunk0 latents rel L2 0.01099 / cosine 0.999941,
restricted visibility 0.00894 / 0.999961, multi-chunk 0.01090 / 0.999943 against
0.05 / 0.999), the full twelve-case replay passes with every case reproducing its
exact frame and sample counts in 458.7 s against 527.4 s, and its own unit test
checks seven shapes against an independent FP64 reference. Evidence:
[`M7 tensor-core attention`](results/yue2_m7_attention_wmma_20260917.json),
[`M7 block geometry`](results/yue2_m7_attention_wmma_geometry_20260917.json).

The geometry is where most of that came from, and the measurement that found it was
an instruction count rather than a timing. At the original 128-thread block the
kernel was at 7.5 TFLOP/s, 15% of the device's fp16 peak, while the reference's
kernel reached 12.4. A static ISA count of the built object showed 2 902
instructions per key batch of which only 64 are WMMA, and 1 312 waves over 40 CUs ×
4 SIMD against 11.2M cycles puts it at roughly **11 cycles per instruction** —
latency-bound at two waves per SIMD, not issue-bound or WMMA-bound. Three
instruction-level attempts came back as measured no-ops: vectorizing the K-fragment
load produced a **byte-identical ISA** (the compiler had already done it) and
tightening `__launch_bounds__` to 3 and 4 blocks per CU changed nothing, because the
shared-memory footprint already limits the block count to one per CU. Widening the
block from 4 waves to 12 (384 threads, 96 rows) with a 32-key batch took the kernel
to **2.13 ms** while leaving the lane-to-column mapping untouched. The lane mapping
is what made that a small change: 16 columns per wave means 8 query rows × 2 query
heads, so the fragment code is independent of how many waves the block has.

At 32 steps the solver is now ~5.3 s of attention, ~14.7 s of projections and ~6 s of
conditioning prefill and other work, so the projections are the largest single item
and run at hipBLASLt's rate.

`scripts/yue2_solver_stage_profile.py` measures that split directly rather than by
differencing two solve lengths. It times one velocity evaluation with HIP events and
splits it by suppressing one launch at a time, so the differences stay pipeline-clean;
inserting a synchronize around each kernel does not work, because with 200 projection
launches per evaluation the sync cost alone exceeds the kernel time being measured. The
result for the production case at 28 layers, 1 299 rows and 2 695 keys:

| Stage | Per evaluation (old geometry) | Per evaluation (now) | At 32 steps | Share |
| --- | ---: | ---: | ---: | ---: |
| Projections (200 launches, 3 662 GFLOP) | 229 ms | 229 ms | **14.7 s** | 56% |
| NAR attention (28 launches) | 136 ms | 83 ms | **5.3 s** | 20% |
| Conditioning prefill (paid once) | — | — | **3.44 s** | 13% |
| Everything else (norms, RoPE, casts, state) | 53 ms | 53 ms | **3.4 s** | 13% |

The projection and attention columns are the same measurement at the two attention
geometries; the solve total is 26.07 s.

The projections are the remaining lever, and they are close to a ceiling. They run at
16.0 TFLOP/s where the same shapes launched back to back by hipBLASLt measure
19.4 TFLOP/s, so three quarters of the library's own in-place rate is already reached;
the runtime already selects the fastest zero-workspace algorithm, and a 4 096³ square
GEMM also measures 21 TFLOP/s, so ~20 TFLOP/s is the library's practical ceiling on
this device against a ~51 TFLOP/s fp16 peak for 40 CUs. The solver is device-bound
rather than host-bound — host enqueue for one evaluation is 28 ms against 419 ms of
device time. Evidence:
[`solver stage profile`](results/yue2_solver_stage_profile_20260917.json).

An earlier version of this section quoted a synchronize-wrapped split of the 7.95 s
two-step solve (3.31 s of attention, 0.94 s of projections, 3.73 s of conditioning
prefill, RoPE and norms). Those numbers are superseded: the syncs drained the pipeline,
which understated the GEMMs and overstated the elementwise remainder.

The attention rewrite is bit-exact rather than merely close: the parity fixture
`tests/fixtures/yue2/operators/nar_attention_parent.npz` holds the parent kernel's
own output bits and the kernel test compares against them exactly. The projection
change cannot be bit-exact (a different GEMM accumulation order is the point), so it
is held to the production gates instead: all three M4 solver gates pass (chunk0
latents rel L2 0.01248 / cosine 0.999923 against 0.01225 / 0.999926, multi-chunk
0.01071 / 0.999944 unchanged, restricted visibility 0.00905 / 0.999960 against
0.00885 / 0.999962), the 18-case AR replay stays inside its floor while improving,
and the three-case greedy session gate passes with every case slightly better
(semantic teacher-forced 98.2% / 97.1% / 96.7%). The kernel keeps a scalar K walk
for head dimensions that are not a multiple of eight, where the rows are not
16-byte aligned; that fallback has its own test, and perturbing it fails the new
`head_dim=100` case while `head_dim=128` still passes. Evidence:
[`M7 attention packing`](results/yue2_m7_attention_packed_20260917.json),
[`M7 projection selection`](results/yue2_m7_gemm_algorithm_20260917.json),
[`M7 row blocking`](results/yue2_m7_attention_20260917.json).

The decoder is faster than the reference's (22.47 s against 69.09 s) and the AR
stage runs at 19.35 tokens/s against 31.97.

<!-- moved from benchmarks/README.md: intro latest-results feed, XTX dynamic-routing stack, YuE2 NAR attention packing -->
## Moved from the compact scoreboard (2026-10-06)

Full narrative moved out of [`benchmarks/README.md`](README.md) to keep that file a
compact scoreboard. The README keeps each heading and a summary; the detail below is
historical evidence, not a topline.

### Latest benchmark narrative (moved 2026-10-06)

**Halo-box Vulkan MTP** (`strix-llama.cpp@03895887abe6`) completes the same Qwen3.6 Q4_K_M 140-turn
replay on Radeon 8060S in **643.08 s** (mean **4.593 s**), and passes **77/96** frozen BFCL
diagnostic cases. Saved hipEngine/llama.cpp HIP MTP times are 793.15/827.10 s, with corrected
hipEngine quality 75/96 and llama.cpp 76/96; gufo is 1,041.49 s and 73/96. The new arm uses BF16
target KV, FP16 draft KV and the same target-plus-NextN tensor bytes. Different backends and outputs
preclude an isolated kernel gain; the small diagnostic does not establish accuracy parity or a
full-gate pass.
[Four-engine table and protocol](mlperf-edge/README.md#latest-halo-box-vulkan-comparison-2026-09-26)
· [Artifact](results/2026-09-26-gfx1151-halo-edge140-bfcl96.json).

A **96-case BFCL quality diagnostic** on the same Qwen3.6 target and speculative configurations
scores hipEngine **75/96**, llama.cpp **76/96**, and gufo **73/96**. All cases complete. Correcting
hipEngine's omitted `parallel_tool_calls` default from disabled to enabled raises its score from
52/96, with 23 newly passing parallel-call cases and no regressions. The unchanged llama.cpp/gufo
outputs are reused. This small diagnostic is not the full accuracy gate or an accuracy-parity
finding. Performance rows below predate the default repair.
[Quality results and protocol](mlperf-edge/README.md#parallel-call-default-repair-2026-09-26) ·
[Artifact](results/2026-09-26-gfx1151-bfcl96-parallel-default.json).

MLPerf Edge Agentic **speculative 140-turn screen**, physical host **gfx1151 / Radeon 8060S**,
Qwen3.6-27B Q4_K_M target tensors, 32K context and concurrency 1:

| Engine | Completed | Mean turn latency | Measured phase | Inline command IoU |
| --- | ---: | ---: | ---: | ---: |
| hipEngine production + Qwen3.6 MTP | 140/140 | 5.665 s | 793.15 s | 0.5586 |
| llama.cpp HIP + Qwen3.6 MTP | 140/140 | 5.908 s | 827.10 s | 0.6423 |
| Patched gufo + Qwen3.8 DFlash2 | 140/140 | 7.439 s | 1,041.49 s | 0.6387 |

All three execute speculation and return valid tool calls. MTP arms use a separate GGUF with all
original target tensor bytes preserved plus NextN weights; gufo uses the original target file.
hipEngine/llama.cpp target KV is BF16, gufo target KV is FP16. Effective cache-inclusive prefill is
4,744 / 6,089 / approximately 8,023 tok/s; client-visible TTFT averages 2.535 / 2.872 / 7.039 s.
Different outputs, tokenization and timing windows preclude a kernel-throughput or accuracy-parity
claim. Inline IoU is not task correctness; see the separate BFCL diagnostic above.
[Protocol and accounting](mlperf-edge/README.md#speculative-140-turn-comparison-2026-09-25) ·
[Paired MTP artifact](results/2026-09-25-gfx1151-edge-speculative-140.json).

Earlier **autoregressive 140-turn screen**, physical host **gfx1151 / Radeon 8060S**, same
Qwen3.6-27B Q4_K_M, BF16 KV, 32K window, concurrency 1, reasoning off and shipped cache policies:

| Engine | Completed | Mean turn latency | Measured phase | Inline command IoU |
| --- | ---: | ---: | ---: | ---: |
| hipEngine production, AR host sampler | 140/140 | 8.925 s | 1,249.47 s | 0.5586 |
| llama.cpp HIP, AR | 140/140 | 9.157 s | 1,282.06 s | 0.6420 |

One fresh-server pass each, with different outputs: not a stable speedup or quality-parity finding.
Both return valid calls without empty/missing/error responses. Harness TPOT has a post-first-chunk
tokenization defect and is not valid decode-rate evidence. BFCL and full performance gates have not
run. [Protocol, commands and breakdown](mlperf-edge/README.md) ·
[Artifact](results/2026-09-25-gfx1151-mlperf-edge-140.json).

A compatibility-patched **gufo + Qwen3.8 DFlash2 draft** completes the same Qwen3.6 target workload
with **FP16 KV**, active speculation and prefix caching:

| Engine | Completed | Mean turn latency | Measured phase | Inline command IoU |
| --- | ---: | ---: | ---: | ---: |
| Patched gufo, Qwen3.6 target + Qwen3.8 DFlash2 | 140/140 | 7.439 s | 1,041.49 s | 0.6387 |

Draft acceptance is 15.79%; prefix token reuse is 96.55%. Effective prefill is approximately 8,023
tok/s (full prompt tokens / pooled prefill seconds, durations reconstructed from rounded server
rates). Client-visible TTFT averages 7.039 s: 132/140 responses buffer tool output until essentially
completion. The prior pair below the speculative table is AR. Different KV/output settings and no
gufo AR control prevent a speculative-speedup or quality-parity claim. The full BFCL gate has not
run.
[Timing definitions and checks](mlperf-edge/README.md#patched-gufo-with-cross-version-dflash2-2026-09-25)
· [Artifact](results/2026-09-25-gfx1151-gufo-dflash-edge-140.json).


Qwen3.8-27B Q4_K_M sampling on **zbook / Radeon 8060S (gfx1151)**: full-vocabulary GPU sampling
achieves **11.61 decode tok/s and 9.63 engine end-to-end tok/s**, 1.34% and 1.63% below the fresh
greedy control. Fast CPU ordering achieves 9.99 decode and 8.53 end-to-end tok/s.

The protocol uses BF16 KV, strict model arithmetic with the sampler algorithm recorded separately,
one active request in a capacity-4 service, MTP/cache off, all 10 category prompts plus 8 heldouts
at natural lengths, 16 output tokens, temperature 0.7, top-p 0.95, no top-k cap, and two
repetitions.

| Path | Selection ms/token | Decode ms/token | Decode tok/s | Decode loss vs greedy | End-to-end tok/s | End-to-end loss vs greedy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy, fresh control | — | 84.95 | 11.77 | — | 9.79 | — |
| Original CPU | 49.17 | 135.59 | 7.38 | 37.5% | 6.55 | 33.3% |
| CPU with redundant sort removed | 25.08 | 111.38 | 8.98 | 23.9% | 7.81 | 20.5% |
| CPU with numeric sorting | 13.17 | 100.11 | 9.99 | 15.1% | 8.53 | 12.8% |
| Original GPU | 48.39 | 132.40 | 7.55 | 36.0% | 6.71 | 31.7% |
| GPU full-vocabulary sort/scan | 0.95 | 86.10 | 11.61 | 1.34% | 9.63 | 1.63% |

Decode rates pool steady transitions, excluding the first two transitions per request. End-to-end
rates divide all output tokens by total `generate_detailed()` wall time, including prefill and every
decode step but excluding model loading, preparation and tokenization. Neither rate is HTTP
throughput or a long-context measurement. No graph replay occurs at this short horizon.

Original CPU/GPU and redundant-sort-removal rows are earlier same-host runs with the same protocol;
their loss percentages use the original greedy control (11.80 decode / 9.82 end-to-end tok/s).
Numeric CPU and sorted GPU share the fresh interleaved control. Versus the originals, CPU
decode/end-to-end improve 35.4%/30.2%; GPU improves 53.8%/43.5%.

All 144 requests complete and all 72 repeat pairs match. CPU generated tokens match the original in
all 36 sampled requests. GPU numerical fixtures and the full-vocabulary c1/c4
lifecycle/state/ownership gate pass; GPU versus CPU or old GPU sampled-token identity is not
required. The short output suite is not a separate task-quality certification. Supported, available
GGUF native sampling is default-on; `HIPENGINE_QWEN35_NATIVE_SAMPLER=0` selects host rollback. This
does not widen supported request shapes or claim gfx1100 hardware validation.
[Commands, correctness checks, and per-request evidence](results/2026-09-21-zbook-fast-cpu-gpu-sampling.json).

September 20 W7900 C1 refresh on physical host **epyc**, GPU0 `0xe282895b62c2b295`: BF16 KV, 512/128
and 4096/128, one warmup and three measured repetitions. Both GGUF models pass 18-prompt graph/eager
identity checks; PARO has repetition-stable IDs, not a newly run independent arithmetic gate. These
are standalone resident-harness snapshots, not HTTP throughput or new arithmetic promotions. MTP,
INT8 KV, and capacity were not re-measured.
[Commands and samples](results/2026-09-20-w7900-gfx1100-v060-headline-refresh.json).

HTTP prefix caching defaults to radix. On W7900, the BF16 layout repair passes all four categories
and four heldouts with active and completed sources: 2,048 teacher-forced rows have zero KL and
exact state against private same-schedule recomputation. The serial-suffix arithmetic comparison is
reported separately; this packet does not validate INT8 prefix reuse.
[Correctness and diagnosis](results/2026-09-20-w7900-prefix-bf16-layout-repair.json).

The separate no-mirror INT8/FP32 prefix reader repair passes the same 16 category/lifecycle scopes
on **epyc GPU1, Radeon RX 7900 XTX**, using Qwen3.8-27B `Q4_K_M`: 2,048 teacher-forced rows have
zero KL and exact retained payload, scales, and state against private same-schedule recomputation.
This is not a W7900 transfer or cross-schedule output-identity claim.
[INT8 ownership evidence](results/2026-09-20-rx7900xtx-prefix-int8-ownership-repair.json).


September 20 C1 refresh on **Framework Desktop / Radeon 8060S**, physical host `gfx1151`:
Qwen3.6-35B-A3B `UD_Q4_K_M` measures 1,418.1 prefill and 56.7 decode tok/s at 512/128; Qwen3.8-27B
`Q4_K_M` measures 404.5 and 12.15. Each has three timing samples and an 18-prompt graph/eager
identity check. Qwen3.8 production MTP completes the ten-prompt natural25 category suite, including
four heldouts, at 22.37 versus 11.30 tok/s true AR (1.979x), with all ten cells exact, engaged and
budget-conformed. These are current snapshots, not an isolated optimization A/B. The Qwen3.6 packed
c2/c4 byte-exact diagnostic fails and is not certified by these C1 results. Other model rows retain
their stated measurement dates.
[Commands, provenance, samples, and limitations](results/2026-09-20-gfx1151-v060-headline-refresh.json).

Merged-tree working baseline on physical host `gfx1151` (Radeon 8060S): the upstream prefix-cache
A/B reproduces the merge screening rows (35B MoE all lanes 28.19 → 33.88 tok/s, 16/27 hits; dense
27B code lanes 5.64 → 7.35 tok/s, 9/18 hits). On the served multi-turn protocol with an in-load
true-AR control, rows that used MTP decode at **25.34 against 12.27 tok/s per request (2.07x)** with
median ITL halved (82.8 → 40.1 ms) at c=1, that per-request advantage is gone at c=4 (9.59 against
9.30), and the c=4 speculative lane loses coverage to activation (2 of 6 rows, 635 `no_provider`
events). Warm prefix hits now speculate too: a hit row restores the draft provider's checkpoint at
its reused boundary and streams its suffix, measuring **82.6 → 35-41 ms median ITL and 1.63-1.82x
lower end-to-end latency** on the served c=1 protocol with byte-identical output. This is a working
baseline, not a promotion or an aggregate MTP throughput claim.
[Baseline artifact](results/2026-09-20-gfx1151-post-merge-baseline-cache-and-mtp-arms.json).

Merge qualification on physical host `gfx1151` (Radeon 8060S): the local MTP/containment branch and
upstream prefix-cache branch pass the CPU and serving integration checks, live cache-hit/lifecycle
checks, and sampled-MTP repeatability smoke. The dense27B serial-oracle numerical probe has a
pre-existing failure reproduced on untouched upstream; this is not full production numerical
qualification or a new performance claim.
[Qualification and limitations](results/2026-09-20-gfx1151-prefix-mtp-merge-qualification.json).

Surya OCR 2 fp32 on **zbook, Ryzen AI MAX+ PRO 395 / Radeon 8060S (gfx1151)**, 12 pages covering
layout/markup, Japanese and mixed script, dense text, tables, blank and degraded pages, and longer
layouts. Both lanes explicitly execute preprocessing, vision, prefill, and a manual greedy loop;
loading is excluded. Three measured repetitions follow a discarded warmup, in separate lane
processes.

| Metric across 12 pages | hipEngine HIP fp32 | transformers torch HIP fp32 |
| --- | ---: | ---: |
| Decode rate | 55.4–57.0 tok/s | 25.1–30.2 tok/s |
| Complete request | 0.199–8.874 s | 0.273–13.732 s |

Median per-page speedup: **2.16x decode, 1.65x end to end**. hipEngine wins end to end on 11/12
pages; blank is 0.438 s versus torch's 0.401 s. All 24 rows pass reference, termination,
repeatability, and output-format gates. Eleven pages require exact generated IDs; the degraded scan
gates its layout structure and records bbox drift (90/1000) under the benchmark's ad-hoc prompt.
Full-page text accuracy is qualified separately with the real training prompt. The final runtime
passes 415 Surya tests with zero skips. Removing redundant upload synchronization is near-flat in
the paired run: decode rate +0.18%, request latency +0.22%; no end-to-end speedup is claimed for
that cleanup. [Final per-page results](results/2026-09-14-gfx1151-surya-final-lanes.json),
[cleanup A/B](results/2026-09-14-gfx1151-surya-upload-cleanup-ab.json),
[protocol and environment](../docs/model-cards/MODEL-SURYA.md#final-lane-comparison-2026-09-14).
Separate processes follow the established protocol; combined-process qualification is tracked in
`docs/REFACTOR.md`.

Full-page transcription is gated against the text drawn on each page, not only against a captured
oracle. Using the checkpoint's real full-page HTML prompt, eight documents (Japanese, mixed script,
dense small text, a ruled table, a blank page, a degraded scan, a 25-line block-heavy page, and a
300-DPI A4 page) all reach a natural EOS with line recall 1.000, line exact rate 1.000, character
error rate 0.0000, and zero reading-order violations; the ruled table reads as 4x8 with 32/32 cells
and a matching header, and a deliberately starved budget is reported as truncation with omissions
rather than passing a prefix. The A4 page is the page-scale case at 2480x3508 (220x156 patch grid,
8580 image tokens): 2108 tokens to a natural EOS, vision 43.297 s, prefill 7.860 s, decode 40.504 s
(52.04 tok/s), 91.891 s end to end (one request); its ground truth is paragraph-level because its
body is wrapped prose. One caveat is recorded: on the degraded scan the HIP lane differs from torch
fp32 on 21 of 616 ids, all bbox coordinate digits, with identical labels and text and a worst
coordinate delta of 4 of 1000 — and torch bf16 differs from torch fp32 on 15 ids there and changes
the decoded text, so the drift is a property of that page's coordinates rather than of the HIP
route. [Final transcription acceptance](results/2026-09-14-gfx1151-surya-final-transcription.json).

Surya OCR 2 is also reachable through hipEngine's OpenAI-compatible server.
`scripts/surya_http_e2e.py` serves the A4 page over `/v1/chat/completions` and verified output
equality with a direct call on 2026-09-12: 2108 completion tokens, 8701 prompt tokens (121 text plus
8580 image), 13 blocks, 12/12 units, CER 0.0000, 32/32 table cells, `stop`. Its historical 119.9 s
HTTP timing is not a final latency measurement. Vision bounds and media form are engine
declarations, so a page-scale model is admitted without editing the server.
[HTTP serving e2e](results/2026-09-12-gfx1151-surya-http-serving-e2e.json).

Text-prefill score tiles take the byte budget's own width and vision tiles are bounded by a shape
envelope (`max(128, rows/32)` rows): the budget's widest tile is within 1.1% of the text optimum at
every measured length, while a dense vision tile costs 19-43%
([text](results/2026-09-13-gfx1151-surya-text-prefill-postfix.json),
[vision](results/2026-09-13-gfx1151-surya-vision-tiling-postfix.json)).

### XTX (RX 7900 XTX) Qwen3.8 `UD-Q4_K_M` / `UD-Q4_K_S` dynamic-routing stack

No valid final W7900 parity row exists: the four-arm A/B below was measured on the XTX, and the
W7900 paired MTP run is withdrawn as invalid (see the dated retraction in
[`CHANGELOG.md`](CHANGELOG.md)).

2026-09-11 four-arm A/B (hipEngine direct, p512/d128, graph-replay decode, medians of 3, all four
arms same-conditions): the UD artifacts vs their plain counterparts. Prefill is tokens/s.

| Model | Prefill plain | Prefill UD | Ratio | Decode plain | Decode UD | Decode ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-Q4_K_M` | 986.0 | **905.6** | **0.918x** | 35.37 | **29.98** | **0.848x** |
| `UD-Q4_K_S` | 946.0 | **893.7** | **0.944x** | 36.66 | **29.49** | **0.804x** |

2026-09-11 decode-parity campaign final re-measure (same conditions; the plain arms also gained from
the shared Q5 local32 owner — plain K_M 34.12 -> 35.37, plain K_S 30.55 -> 36.66): the four levers —
IQ4_XS gate/up dual+SiLU, IQ4_NL local32, the split/scale IQ (IQ3_S/IQ3_XXS/ IQ2_S/IQ2_XS) local32
family, and the Q5 dense local32 single — took UD decode 26.20 -> **29.98** (K_M, +14.4%) and 25.53
-> **29.49** (K_S, +15.5%), pure-kernel 35.23 -> 30.26 and 36.16 -> 30.02 ms/tok, 898 -> 831 and 918
-> 839 launches/tok. Both artifacts pass the tokenized category gate on the final stack (K_M max
1.484e-2, K_S max 2.014e-2, top-1 99.91%); K_M's local32-family tail is pinned at its admitted state
(all four IQ3_S decode slots strict). Remaining decode levers: the Q5 MoE selected-expert path (2.22
ms/tok K_M on the direct GEMV), Q3_K strict decode (1.43/2.43 ms/tok), and the Q5 gate/up dual.
([final rollup](results/final-decode-campaign-2026-09-11/).)

MTP for these artifacts is now **admitted**: the U6 certification records are complete,
`_UD_MTP_PRESET_FINGERPRINTS` carries both fingerprints, and the artifacts derive the `mtp` scope
alongside `ar`. The admitted scope is width c1 and the 4-95 token context bucket, and it is the
measured scope — c2 K2 engages and holds `ar_exact` but reaches only 1.0418x, c4 has no production
physical width cell, c8 runs out of memory at capacity 8 on a 24 GB card, and above 1023 context the
adapter refuses MTP while the packed verifier stops batching. An admission check with no request
field, no diagnostic flag and no in-process grant measures `UD-Q4_K_M` AR 14.23 -> MTP **34.32**
tok/s (**2.4126x**) and `UD-Q4_K_S` AR 15.19 -> MTP **35.71** tok/s (**2.3517x**), 10/10 engaged and
10/10 `ar_exact`, on the server-path diagnostic denominator
([admission check](results/2026-09-12-ud-gfx1100-mtp-automatic-admission.json),
[width census](results/2026-09-12-ud-gfx1100-mtp-width-cells.json)). That denominator is not the
resident graph-replay leaf used below, so it does not replace these rates.

The retained paired measurement (c1, natural25, B3, ten prompts, two repeats, recorded production
graph replay for the true-AR arm), taken on a clean worktree at `92c7e3dc4`:

| Tier | UD AR | Plain AR | UD / plain AR | UD MTP B3 | Plain MTP B3 | UD / plain MTP | UD MTP / AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | 32.922 | 38.373 | **0.858x** | 50.231 | 65.347 | **0.769x** | **1.5258x** |
| `Q4_K_S` | 32.311 | 41.135 | **0.785x** | 49.356 | 70.092 | **0.704x** | **1.5275x** |

All four arms have complete 20-row-per-group evidence, deterministic repeats, GPU/CPU acceptance
agreement, and a positive MTP/AR ratio. The `Q4_K_M` arms are generated-ID exact and both carry
`speed_claim_eligible: true` from a clean worktree. `Q4_K_S` carries the recorded `general_ja_plan`
exactness divergence (2/20 rows) described below, which the suite scores as `correctness_failed` and
so marks `speed_claim_eligible: false`; the `Q4_K_S` row is published as a measured rate with that
caveat, not as an eligible speed claim. The remaining gap is concentrated in MTP compute: UD trails
plain by 14.2%/21.5% in AR but 23.1%/29.6% in MTP.
([paired artifact](results/2026-09-13-ud-gfx1100-paired-clean-provenance.json),
[predecessor, superseded](results/2026-09-13-ud-gfx1100-rounded-norm-fixed5120.json),
[provenance audit](../worklog/entries/20260913T114312.816781Z-lhl-ud-claim-evidence-audit-c22a97.md).)

Those rates follow the rows 2-4 local32 IQ verifier sibling (`2ac44d7a7`), the Q5_K gate/up pair row
gate, the Q8_0 attention K/V rowtile route, the Q5T16 single-wave verifier rowtile, and the rounded
fixed-5120 norm leaf (all `2026-09-13`), which together moved UD MTP B3 35.541 -> **50.231** (K_M,
+41.3%) at flat AR; the K_S progression 33.061 -> **49.356** carries the same exactness divergence
at both ends.

**Provenance of the per-lever deltas.** The incremental before/after figures quoted in the per-lever
paragraphs below were measured on worktrees that the suite records as `dirty: true`, so their own
provenance gate marks them `speed_claim_eligible: false`. They remain valid as kernel- and
verifier-level diagnostics, and the verifier sub-window A/Bs they rest on are separate measurements,
but only the retained table above carries `speed_claim_eligible: true`. Re-deriving each lever's
end-to-end delta on a clean tree is tracked in the provenance audit entry.

The rows 2-4 local32 IQ verifier sibling gives each block several prompt rows over the same local32
IQ decode geometry, with every row bit-identical to the rows == 1 owner's output for that row; at
kernel level it is 2.0-4.3x the strict per-row GEMV at rows 2-4 and covers 94.1% (K_M) / 85.9% (K_S)
of the rows 2-7 dead-zone MACs. The block verifier also had to bind the dense-IQ execution-owner
session, without which its raw-IQ rows 2-4 kept the strict owner. All four section-6.1 arms still
pass with at least 24x margin on the binding mean limit and 100% top-1 overall and per category, and
a fresh-process reproduction matches all sixteen arm numbers to the last digit.
([kernel headroom](results/2026-09-12-ud-gfx1100-phase4-local32-rows-headroom.json),
[numerics gate](results/2026-09-12-ud-gfx1100-phase4-ar-verify-numerics.json),
[gate reproduction](results/2026-09-12-ud-gfx1100-phase5-ar-verify-numerics.json),
[implementation entry](../worklog/entries/20260912T092947.074218Z-ud-phase4-lane-ud-phase4-local32-rows-sibling-103062.md).)

The Q8_0 attention K/V route removes the last prefill-sized owner from the verifier.
`gguf_q8_0_t16_prefill_wmma` ran the ten `(5120, 1024)` Q8_0 `attn_k`/`attn_v` projections at
verifier rows as one wave32 per block with 32 blocks total — 122.6 us per call, 45 GB/s on 5.6 MB
tensors — for 0.858 ms/step, or 2.0% of verifier kernel time. Admitting those shapes to the
128-thread `q8_0_t16_rowtile_gemv` owner, which reads each tile once for four rows, runs the same 84
calls per step at 51.8 us each for 0.363 ms/step: **-0.495 ms/step on the Q8_0 family (-57.7%)** at
an unchanged call count. The generated token sequence is unchanged, and the section-6.1 gate
improves on every metric — mean/p95/p99/max KL **3.02e-05 / 1.23e-04 / 2.81e-04 / 3.66e-04** against
3.92e-05 / 1.88e-04 / 4.06e-04 / 4.06e-04 before, top-1 1.0000, two deterministic repeats. The
paired arm measures UD-Q4_K_M 45.973 -> **46.192** tok/s (+0.48%) against a plain-control spread of
-0.31%/+0.18%, and UD-Q4_K_S 46.990 -> **47.023** (+0.07%), which tracks the shape count: K_M
carries ten of these projections and K_S three.
([census](results/2026-09-13-ud-gfx1100-q8-rowtile-attn-kv-census.json),
[numerics gate](results/2026-09-13-ud-gfx1100-q8-rowtile-attn-kv-ar-verify.json).)

The rounded add+rmsnorm leaf now has a fixed-5120 owner too. It was the last norm-family item in the
verifier without one, and it carried the same defect the plain generic owner had: one block per row,
but a runtime-trip-count loop over `hidden_size` with no register cache, so it read the residual and
the addend twice and paid the nine-barrier tree. `gguf_norm_fixed5120_wave256_kernel` gains a
`kRoundSum` template parameter that makes both the reduction and the residual output consume
`bf16(bf16(x) + bf16(add))`, the `add+rmsnorm` layer gets a `rounded_bf16_out_fixed5120_wave256`
variant of it, and gfx1100 declares `GGUF_ROUNDED_NORM_RESIDUAL_DECODE_POLICIES` for
`2 <= rows <= 8`. The interleaved A/B (three baseline runs, two candidate runs) puts the family at
**12.640 -> 5.171 ms over 12 steps** (**1.053 -> 0.431 ms/step**, 13.38 -> 5.47 us per call, -59.1%)
and the whole verifier at **36.760 -> 36.321 ms/step (-1.19%)** at an unchanged 985 calls/step, with
the two bands not overlapping. The leaves are **byte-identical to their generic counterparts at rows
2/3/4/5/6/8**, so the section-6.1 gate is **identical to the last digit** to the parent commit's run
(mean/p95/p99/max KL **2.503e-05 / 1.654e-04 / 2.930e-04 / 2.971e-04**, top-1 **1.0000** overall and
per category and per budget). The paired suite follows: MTP B3 rises **49.371 -> 50.131 tok/s**
(UD-Q4_K_M, +1.54%) and **48.294 -> 48.634** (UD-Q4_K_S, +0.70%) while the true-AR denominator stays
flat (32.750 -> 32.705 and 32.098 -> 32.081), which is what a verifier-only change must do. All four
paired arms are `binding_passed` with `timing_evidence_valid`. Rollback:
`HIPENGINE_GGUF_ROUNDED_NORM_FIXED5120=0`.
([artifact](results/2026-09-13-ud-gfx1100-rounded-norm-fixed5120.json),
[worklog](../worklog/entries/20260913T090609.044291Z-lhl-ud-rounded-norm-fixed5120-fa5016.md).)

The fixed-5120 norm leaf now reaches the verifier row slab. The kernel and both of its registry keys
already existed on this backend, but only the gfx1151 package declared
`GGUF_NORM_RESIDUAL_DECODE_POLICIES` and its table admits `rows == 1` alone, so every W7900 call
fell through to the generic local256 owner - which has a runtime-trip-count loop and no register
cache, so it reloads `x` and `add` for its second pass and pays nine tree barriers. That covers the
rows-3 verifier slab and the rows-1 decode alike. Both fixed-5120 entry points now accept rows 1-8
and launch one block per row, and the gfx1100 package declares the policy for rows 1-8 under both
the plain and the UD-preset-extended keys. One block owns one row, so every per-thread partial, the
reduction tree, the `rsqrtf` argument and the epilogue are unchanged, and the leaves are
**byte-identical to their generic counterparts at rows 1/2/3/4/6/8**. The verifier A/B puts the
`add_rmsnorm` leaf at **0.770 -> 0.329 ms/step** (770.07 -> 328.56 us/step, 64 calls, **12.03 ->
5.13 us** per call, -57.3%) and the whole verifier at **37.067 -> 36.6206 ms/step (-1.21%)** at an
unchanged 985 calls/step. Because the change is bit-identical, the movement it produces is a pure
speed effect: the same 64 norm launches per step at 16.9 -> 5.9 us each is about -0.7 ms on a 30.5
ms single-row step, and the paired suite measures true-AR decode at **31.904 -> 32.750 tok/s**
(UD-Q4_K_M, +2.65%) and **31.303 -> 32.098** (UD-Q4_K_S, +2.54%). The MTP B3 step is roughly twice
as long, so the same absolute saving is about half the percentage and sits inside the
acceptance-driven spread (UD-Q4_K_M 49.408 -> 49.371, UD-Q4_K_S 48.548 -> 48.294). The section-6.1
teacher-forced gate passes on both repeats at mean/p95/p99/max KL **2.503e-05 / 1.654e-04 /
2.930e-04 / 2.971e-04** with top-1 **1.0000 overall and in every category and at every budget**, and
all four paired arms are `binding_passed` with `timing_evidence_valid`.
([artifact](results/2026-09-13-ud-gfx1100-norm-fixed5120-row-slab.json),
[worklog](../worklog/entries/20260913T073710.202482Z-lhl-ud-norm-fixed5120-rowslab-8c2632.md).)

The strict dense IQ row slab now covers the verifier's row count instead of sitting below it.
`gguf_iq_dense_strict_kernel` is the exactness-contract owner for Q3_K/IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS,
and `grid.y` is `ceil(rows/R)`, so at the 3-row native verifier the old largest-slab-at-or-below
rule picked `R=2` and read every weight slice **twice**. The smallest slab at or above the row count
makes `grid.y` one. An interleaved A/B (three old-rule runs, two new-rule runs) puts the strict
family at **4.264 -> 3.179 ms/step (-25.4%)** and the whole verifier at **38.275 -> 37.039 ms/step
(-3.23%)**, with no overlap between the two bands. The change is arithmetic-neutral by the kernel's
declared contract - `R` only changes which prompt rows share a block, padding rows load `0.0f` and
are never stored - and the section-6.1 gate confirms it directly by reporting **identical numbers to
the last digit** under both rules on UD-Q4_K_M (mean/p95/p99/max **3.435e-05 / 2.112e-04 / 2.904e-04
/ 2.952e-04**, top-1 1.0000, two deterministic repeats); UD-Q4_K_S passes at 1.871e-05 / 1.115e-04 /
3.704e-04 / 4.865e-04. The paired suite does not separate this change from run-to-run spread
(UD-Q4_K_M flat, UD-Q4_K_S +3.39% against an AR denominator that moved +2.9%), so the retention
rests on the verifier sub-window A/B and the exact gate identity.
([artifact](results/2026-09-13-ud-gfx1100-iq-dense-strict-row-slab-cover.json),
[worklog](../worklog/entries/20260913T063400.608406Z-lhl-ud-iq-dense-row-slab-cover-5bb456.md).)

The Q5T16 single-wave route retires the four-wave WG128 geometry from the verifier rows-2-8 rowtile.
The four-wave owner runs four wave32 waves and sums their partial vectors through shared memory; the
single-wave owner runs one wave32 per output block over eight columns with each lane owning eight
contiguous `k` inside the 256-element block, so the subblock `d`/`dmin` decode hoists out of the
inner loop and the block needs no cross-wave exchange or `__syncthreads()`. On the verifier the Q5_K
family falls **11.75 -> 7.98 ms/step (-32%)** across 126 in-window calls per step, at 1.05x-1.58x
per call on all six Q5_K shapes, and the whole-kernel step falls 40.9 -> 38.4 ms/step. The paired
arm measures UD-Q4_K_M MTP B3 46.192 -> **49.409** tok/s (+6.96%) at an unchanged AR denominator
(31.909 -> 31.904), so MTP/AR rises 1.4476 -> **1.5487x**. The plain control arms carry no Q5_K
weights and move +1.16%/+0.41%, which bounds the session spread. The four-wave entry point stays
registered as the parent-parity owner that the grouped rows6/rows8 variants are bit-identical to,
and the single-wave owner is selected by policy with `HIPENGINE_GGUF_Q5_T16_ROWTILE_SINGLE_WAVE=0`
as the rollback. ([artifact](results/2026-09-13-ud-gfx1100-q5t16-single-wave-rowtile.json),
[worklog](../worklog/entries/20260913T041334.891199Z-lhl-ud-q5t16-single-wave-rowtile-06039f.md).)

The 2026-09-11 baseline this compares against measured UD-Q4_K_M 31.993 AR / 35.541 MTP B3 (1.1109x)
and UD-Q4_K_S 31.311 / 33.061 (1.0559x), with plain controls at 37.186 / 63.465 and 39.565 / 64.094.
Across the runs since, both UD AR arms have stayed within 0.3% and the plain controls within 3.2%,
which bounds the run-to-run spread.
([baseline artifact](results/paired-ud-plain-mtp-c1-natural25-b3-graph-xtx.json),
[invalidated eager-denominator attempt](results/paired-ud-plain-mtp-c1-natural25-b3-xtx.json).)

Earlier revisions of this section published a W7900/XTX census comparison (46,913 vs 30,263 µs/token
pure, localised to two local32 GEMV kernels at 3.84x and 3.33x). **That is withdrawn**: it read a
contended GPU0 census as a clean device property.

Both artifacts pass the tokenized 18-prompt category/heldout screen
(`scripts/gguf_ud_combined_stack_gate.py --category-heldout`, real tokenizer
+ chat template, incumbent-extended 512-token prompts, 1170 teacher-forced
positions, seeds 7/11/23): K_S with the full shipped stack (max 5.1e-3, top-1 99.83%); K_M with the
Q3_K W4A16 prefill route pinned strict for `layers.0.ffn_up` only - the per-tensor bisection showed
that earliest Q3_K tensor carries ~92% of the route's max-row KL tail (its 1-ULP accumulation-order
flips get the most downstream amplification), so pinning it recovers the envelope (max 2.8e-2, p99
1.9e-3, top-1 99.74%) at ~3.4% prefill cost. Everything else - IQ4_XS dual, coop64/coop32 owners,
IQ2 additions, local32 decode - is bit-exact vs the incumbent once that slot reverts. Next lever: a
precision-preserving Q3_K owner (strict accumulation association with shared decoded weights, or a
higher-precision split representation); cooperative geometry alone cannot help.
([gate artifacts](results/combined-stack-gate2/perslot-2026-09-11/),
[four-arm artifacts + bisection](results/final-four-arm-perslot-2026-09-11/),
[pre-pin record](results/final-four-arm-2026-09-10/).)


### Radeon 8060S: YuE2 3B NAR attention packing and projection selection

The NAR attention kernel walked the key/value cache once per (query row, query head) pair, so a 1
299-frame song re-read 27.9 GB of K/V per call. Blocks now own eight query rows
(`YUE2_NAR_ROWS_PER_BLOCK`) and reuse every K and V element they load across those rows; the K row
and the query row are read eight and four elements per instruction instead of one, which is what a
lane owning one key had been asking the L1 for 32 sectors at a time; and the V walk steps by pointer
instead of multiplying and branching per key. `rocprofv3 --pmc` on the previous kernel measures why
the packing mattered more than the traffic: 3.5e8 cycles carried 3.7e9 VALU instructions at **19%
occupancy**, so it was stalled rather than bandwidth-bound, and the same run after the change
reaches **93%**. The projection path had a second, larger defect: both YuE2 runtimes took the first
hipBLASLt algorithm hipBLASLt returned, and that entry is 2.9-4.2× slower on these shapes than the
measured best, which the same wrapper already documented as its fast heuristic. Both now select by
measured index.

| Measurement | Before | After | Ratio |
| --- | ---: | ---: | ---: |
| `yue2_nar_attention_kernel`, 1 299 rows / 2 695 keys, per call | 177.22 ms | **19.33 ms** | **9.17x** |
| The same kernel, tile maximum vectorized (paired, same session) | 32.82 ms | **31.34 ms** | **1.05x** |
| The same kernel, softmax weights stored key-major (paired, same session) | 27.40 ms | **26.38 ms** | **1.04x** |
| The same kernel, dot-product row loop specialized and walks unrolled (paired) | 26.27 ms | **19.33 ms** | **1.36x** |
| `yue2_nar_attention_wmma_kernel`, same shape, per call | 20.1 ms | **3.85 ms** | **5.1x** |
| The same kernel, block widened to 384 threads and the key batch to 32 (paired) | 3.85 ms | **2.13 ms** | **1.84x** |
| NAR projections, one 2-step solve, 800 GEMMs | 3.89 s | **0.94 s** | **4.14x** |
| NAR solve of `mandarin-off-s1234`, 2 ODE steps | 27.76 s | **5.14 s** | **5.40x** |
| NAR solve of the same case, product 32 ODE steps | 443.4 s | **26.07 s** | **17.01x** |
| Full replay of the same case, 32 steps (solve + decode) | 465.9 s | **46.16 s** | **10.09x** |

All rows are gfx1151 (zbook) measurements. The kernel row is a median of six batches of five calls;
every replay row was run on the same host with the gate's own JSON as the source, and the 32-step
pair uses the protocol the reference's own 27.32 s figure was measured under, which puts the solver
16.2× behind the pinned upstream before this work and **1.05× ahead** of it now. Eight rows per
block is a measured optimum: four rows lands at 22.53 ms, sixteen at 25.39 ms and thirty-two at
88.50 ms, where shared-memory and register pressure take over.

Per-call times on this host drift about 10% between batches — the same kernel source measures
27.4-28.5 ms in one batch and 32.0-33.4 ms in another — so the last three rows are quoted as paired
same-session ratios, alternating the two sources within one batch. What they change: the per-tile
maximum walked the tile's shared-memory scores one float at a time, 128 requests per row in a single
dependent `fmax` chain, and it now reads four entries per instruction into four independent
accumulators; the softmax weights were stored row-major, so one key's weights for eight rows cost
eight index computations against the runtime block size and eight shared-memory requests, and they
are now stored key-major, eight consecutive floats per key; and the row loop inside the dot product
was rolled at 46 instructions per (row, eight dimensions) against eight multiply-adds, because its
bound is only known at run time — a full row set now takes an unrolled path, and both accumulation
walks carry running pointers and a 32-bit trip count. All three changes are bit-exact — a maximum
over a set is exact and order-independent for finite scores, the sums still walk each row
key-ascending, and the dot products keep their order — and all three are confirmed against the
recorded parent-bits fixture. The third is the largest: it removes **38% of the kernel's
instructions** (12 581 to 7 816 per lane-tile, with vector ALU down 36%, scalar ALU 45% and global
loads 64%), measured with `rocprofv3 --pmc`, which is deterministic where the wall clock is not.

What is left is a kernel-design change rather than more loop surgery. Profiling the pinned upstream
on the same case puts its own attention kernel at **4.14 s** for the whole 32-step solve (1 792
calls at 2.31 ms, 12.4 TFLOP/s); this kernel's share is about 39 s, so it is **9.4×** off a
tensor-core flash attention. The scalar FP32 ceiling on 40 CUs is 25.6 TFLOP/s and this kernel keeps
roughly a quarter of its instructions as useful arithmetic after the softmax reductions, the weight
exchange and the loads, so even a perfect scalar kernel lands near 6 TFLOP/s — about 8.5 s here.
Closing the rest needs matrix cores, which is what the reference uses.

`yue2_nar_attention_wmma_kernel` is that tensor-core path: a second attention for the production
head geometry (16 query heads over 8 key/value heads at head_dim 128) with f16 WMMA operands, f32
score accumulation, a 16-key tile per lane-half reduction, K and V sharing one staged buffer, and an
f16 output accumulator rescaled by the online softmax — the same arithmetic class as the reference.
Its fragment contracts follow the in-tree Laguna flash attention, which preserves llama.cpp's
`fattn-mma-f16` design. It runs the production shape in **2.13 ms per call against the scalar
kernel's 19.0 ms (9.3×)**, faster than the reference's own 2.31 ms dispatch, and takes the product's
32-step solve to **26.07 s against the reference's 27.32 s (1.05× faster)**. It changes arithmetic
by design, so the scalar kernel stays registered as the strict fallback behind
`HIPENGINE_YUE2_NAR_ATTENTION=scalar` and this variant is held to the production gates instead of
the parent-bits fixture: all three M4 solver gates pass (chunk0 latents rel L2 0.01099 / cosine
0.999941, restricted visibility 0.00894 / 0.999961, multi-chunk 0.01090 / 0.999943 against 0.05 /
0.999), the full twelve-case replay passes with every case reproducing its exact frame and sample
counts in 458.7 s against 527.4 s, and its own unit test checks seven shapes against an independent
FP64 reference. Evidence:
[`M7 tensor-core attention`](results/yue2_m7_attention_wmma_20260917.json),
[`M7 block geometry`](results/yue2_m7_attention_wmma_geometry_20260917.json).

The geometry is where most of that came from, and the measurement that found it was an instruction
count rather than a timing. At the original 128-thread block the kernel was at 7.5 TFLOP/s, 15% of
the device's fp16 peak, while the reference's kernel reached 12.4. A static ISA count of the built
object showed 2 902 instructions per key batch of which only 64 are WMMA, and 1 312 waves over 40
CUs × 4 SIMD against 11.2M cycles puts it at roughly **11 cycles per instruction** — latency-bound
at two waves per SIMD, not issue-bound or WMMA-bound. Three instruction-level attempts came back as
measured no-ops: vectorizing the K-fragment load produced a **byte-identical ISA** (the compiler had
already done it) and tightening `__launch_bounds__` to 3 and 4 blocks per CU changed nothing,
because the shared-memory footprint already limits the block count to one per CU. Widening the block
from 4 waves to 12 (384 threads, 96 rows) with a 32-key batch took the kernel to **2.13 ms** while
leaving the lane-to-column mapping untouched. The lane mapping is what made that a small change: 16
columns per wave means 8 query rows × 2 query heads, so the fragment code is independent of how many
waves the block has.

At 32 steps the solver is now ~5.3 s of attention, ~14.7 s of projections and ~6 s of conditioning
prefill and other work, so the projections are the largest single item and run at hipBLASLt's rate.

`scripts/yue2_solver_stage_profile.py` measures that split directly rather than by differencing two
solve lengths. It times one velocity evaluation with HIP events and splits it by suppressing one
launch at a time, so the differences stay pipeline-clean; inserting a synchronize around each kernel
does not work, because with 200 projection launches per evaluation the sync cost alone exceeds the
kernel time being measured. The result for the production case at 28 layers, 1 299 rows and 2 695
keys:

| Stage | Per evaluation (old geometry) | Per evaluation (now) | At 32 steps | Share |
| --- | ---: | ---: | ---: | ---: |
| Projections (200 launches, 3 662 GFLOP) | 229 ms | 229 ms | **14.7 s** | 56% |
| NAR attention (28 launches) | 136 ms | 83 ms | **5.3 s** | 20% |
| Conditioning prefill (paid once) | — | — | **3.44 s** | 13% |
| Everything else (norms, RoPE, casts, state) | 53 ms | 53 ms | **3.4 s** | 13% |

The projection and attention columns are the same measurement at the two attention geometries; the
solve total is 26.07 s.

The projections are the remaining lever, and they are close to a ceiling. They run at 16.0 TFLOP/s
where the same shapes launched back to back by hipBLASLt measure 19.4 TFLOP/s, so three quarters of
the library's own in-place rate is already reached; the runtime already selects the fastest
zero-workspace algorithm, and a 4 096³ square GEMM also measures 21 TFLOP/s, so ~20 TFLOP/s is the
library's practical ceiling on this device against a ~51 TFLOP/s fp16 peak for 40 CUs. The solver is
device-bound rather than host-bound — host enqueue for one evaluation is 28 ms against 419 ms of
device time. Evidence: [`solver stage profile`](results/yue2_solver_stage_profile_20260917.json).

An earlier version of this section quoted a synchronize-wrapped split of the 7.95 s two-step solve
(3.31 s of attention, 0.94 s of projections, 3.73 s of conditioning prefill, RoPE and norms). Those
numbers are superseded: the syncs drained the pipeline, which understated the GEMMs and overstated
the elementwise remainder.

The attention rewrite is bit-exact rather than merely close: the parity fixture
`tests/fixtures/yue2/operators/nar_attention_parent.npz` holds the parent kernel's own output bits
and the kernel test compares against them exactly. The projection change cannot be bit-exact (a
different GEMM accumulation order is the point), so it is held to the production gates instead: all
three M4 solver gates pass (chunk0 latents rel L2 0.01248 / cosine 0.999923 against 0.01225 /
0.999926, multi-chunk 0.01071 / 0.999944 unchanged, restricted visibility 0.00905 / 0.999960 against
0.00885 / 0.999962), the 18-case AR replay stays inside its floor while improving, and the
three-case greedy session gate passes with every case slightly better (semantic teacher-forced 98.2%
/ 97.1% / 96.7%). The kernel keeps a scalar K walk for head dimensions that are not a multiple of
eight, where the rows are not 16-byte aligned; that fallback has its own test, and perturbing it
fails the new `head_dim=100` case while `head_dim=128` still passes. Evidence:
[`M7 attention packing`](results/yue2_m7_attention_packed_20260917.json),
[`M7 projection selection`](results/yue2_m7_gemm_algorithm_20260917.json),
[`M7 row blocking`](results/yue2_m7_attention_20260917.json).

The decoder is faster than the reference's (22.47 s against 69.09 s) and the AR stage runs at 19.35
tokens/s against 31.97.

## Qwen3.8 Flash Next HTTP prefill and decode — October 22–23

Moved from the compact scoreboard 2026-11-06 to make room for the Muse Glimmer
DFlash result; superseded by the current production rates section. Dated
diagnostic timings, preserved verbatim.


On Framework Desktop / Radeon 8060S (`gfx1151`), Qwen3.8-Flash-Next
`UD-Q4_K_XL` with a `Q8_0` MTP sidecar, production profile and BF16 KV,
the October 22 HTTP comparison isolates batch-decode attention and selection
changes. Both arms use one active request, fresh prompts, prefix cache off,
64 greedy outputs, MTP budget 3 and up to 4096-token idle prefill chunks.
Each cell is the median of four categories and three measured repetitions
after one warmup per case and arm.

| Fresh prompt | AR prefill before → after | MTP prefill before → after | AR decode before → after | MTP decode before → after |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1319.3 → 1314.3 | 1100.8 → 1091.2 | 15.315 → 17.082 (+11.54%) | 37.986 → 36.799 (−3.13%) |
| 4,096 | 1654.4 → 1644.6 | 1325.5 → 1305.5 | 12.153 → 14.676 (+20.76%) | 37.440 → 36.783 (−1.75%) |

All rates are tok/s. MTP prefill includes predictor priming; decode measures
63 first-to-last-output transitions, not whole-request throughput. All 208
canonical and category/heldout outputs match their baselines. A counterbalanced
old/new MTP rerun did not reproduce the table's slowdown: median paired change
−0.001%, with all eight cases between −0.194% and +0.016%. No MTP gain is claimed.
These are diagnostic timings: inherited strict-teacher numerical findings remain open,
and this exact change does not establish a new numerical-quality verdict.
[Protocol, samples and correctness checks](results/2026-10-22-gfx1151-flashnext-batch-decode.json).

An October 23 comparison on the same host, model and execution profile reduces
MTP partial-acceptance restoration overhead by combining cursor uploads.
The synchronized diagnostic covers 56 partial restores across nine requests
at 1,024, 1,537 and 4,096 prompt tokens, each generating 32 tokens.

| Partial-acceptance restore | Before | After |
| --- | ---: | ---: |
| Median restore window | 1.503 ms | 1.211 ms (−19.4%) |
| Cursor uploads per restore | 24 | 1 |

The separate uninstrumented 208-request comparison preserves every output and
shows no per-case median decode regression. This is a restore-window improvement,
not an isolated end-to-end speedup claim.
[Commands, state checks and all timing samples](results/2026-10-23-gfx1151-flashnext-mtp-cursors.json).

A subsequent same-host comparison enables a request-local subset of the MTP
output head: a fixed token prefix plus special tokens and committed-history
rows. Target verification is unchanged. Against the cursor-upload baseline,
median MTP decode improves **6.10–6.79%** across the eight 1K/4K canonical
cases using the same protocol above. The 18 category/heldout cases use natural
prompt lengths and 32 outputs (31 decode transitions), with the same warmup,
repetition and alternating-arm schedule. In those cases, code
and English improve **6.59–7.48%**, Japanese changes by −0.03% to +0.19%, and
mixed-language cases improve 0.08–3.11%. Japanese requests mostly select the
full-head fallback because of recent vocabulary misses. AR changes by less
than 0.1% in either direction.

All 208 output sequences and acceptance rates match the previous baseline.
Greedy and sampled public controls, repeatability and cancellation/reuse checks
pass. These are native diagnostic timings, not a new cross-engine comparison
or a resolution of the inherited numerical findings above.
[Source, commands, route checks and per-case samples](results/2026-10-23-gfx1151-flashnext-mtp-subset-head.json).

Request-local prompt lookup now supplies copied candidates when a committed
suffix matches earlier text. The target still verifies every candidate. With
that addition, the same model, host and protocols above show no suite speedup
against the subset-head baseline:

| Suite | Change in per-case median MTP decode |
| --- | ---: |
| Eight 1K/4K canonical cases, 64 outputs | −0.13% to 0.00% |
| Eighteen category/heldout cases, 32 outputs | −0.13% to +0.03% |

All 208 output sequences and acceptance results match. Separate greedy and
sampled copy controls exercise lookup and preserve output IDs; varied prose
uses neural proposals. Those controls ignore EOS and are not a copy-throughput
claim. Six cancellation/reuse checks pass.
[Commands, controls and samples](results/2026-10-23-gfx1151-flashnext-prompt-lookup.json).

The exact fused router selection/BF16 cast now runs by default. Against the
prompt-lookup baseline on the same Radeon 8060S and canonical protocol above:

| Fresh prompt | AR before → after (tok/s) | MTP before → after (tok/s) |
| --- | ---: | ---: |
| 1024 tokens | 17.153 → 17.177 | 39.273 → 39.235 |
| 4096 tokens | 14.694 → 14.714 | 39.063 → 39.041 |

Rates pool 63 decode transitions per request across four categories and three
measured repetitions per arm (harmonic mean of request rates). All 208 canonical
and category/heldout outputs and acceptance results match. The four-row router
API window falls from 17.844 to 16.752 microseconds, but this does not establish
an end-to-end MTP speedup. The public trace confirms fused execution; four device
cases preserve exact selection, routing and cast bits, and four expert tests pass.
[Source, commands, attribution and samples](results/2026-10-23-gfx1151-flashnext-router-default.json).

## Muse Glimmer DFlash Gate-B pairing — zbook, November 6

Archived from the topline 2026-11-10 when the Desktop pairing against
llama.cpp upstream HEAD refreshed the Muse section. Preserved because the
MUSE-GLIMMER campaign's Gate B records reference the 21.3 tok/s target.

Muse Glimmer 30B GGUF `Q4_K_M`, host **zbook / Radeon 8060S** (`gfx1151`),
DFlash block-diffusion speculative decode (draft budget 4), greedy, one
request. Ten natural mtpbench prompts (code / general / Japanese), 512
outputs, three measured repetitions after warmup. Decode uses the
cross-engine transition boundary: output tokens minus the prompt-produced
first token, divided by the post-prefill decode wall.

| Engine | Decode tok/s |
| --- | ---: |
| hipEngine DFlash | 21.6 |
| llama.cpp `draft-dflash` | 21.3 |
| hipEngine AR (no draft) | 10.9 |

hipEngine DFlash decode exceeded the llama.cpp `draft-dflash` server on the
same suite and was 1.98x its own no-draft AR, with every generated ID equal
to true greedy AR token-for-token and draft acceptance 0.49. The llama.cpp
side ran commit `e0f142d5` against an existing server; the hipEngine side
predates the shared-row attention, grouped-GEMV, and adaptive-depth levers.
[hipEngine artifact](results/2026-11-06-gfx1151-muse-glimmer-hipengine-dflash-mtpbench.json) ·
[llama.cpp baseline](results/2026-11-06-gfx1151-muse-glimmer-llamacpp-dflash-mtpbench-baseline.json).

## Qwen3.8 Flash Next October qualification and production route evidence

### Qwen3.8 Flash Next dense Q8 checked/full-row qualification

On the Radeon 8060S/gfx1151 host `55ea6c509d0b49eea8de7094a1023668`, the
separately registered checked-int32/full-four-row dense Q8 DPP sibling was
qualified on natural activations and complete model state. The candidate
remains diagnostic-only; the generic DPP parent remains the production path.

The natural-input owner screen covers six canonical cases and six declared Q8
geometries with **594 candidate captures**. Complete owner-operation ratios
are 1.454x at p512, 1.458x at p1024 and 1.466x–1.467x across four category
p4096 cases; geometric mean is **1.463x**. Every capture is full-output
bit-identical, input/raw-weight immutable and finite; teardown is clean.

The full-state gate covers all 12 canonical category/shape cases with
parent/candidate/candidate/candidate/parent arms, 16 decode steps and full KV
hashes: **3,564 candidate calls**, exact prefill/decode logits, exact recurrent
state/layout, exact full KV bytes and exact token IDs/repeats, with zero
teardown allocations. This is operation and correctness evidence, not request
throughput. A complete-engine A/B remains required before any default decision.
[Protocol, artifacts and identities](results/2026-10-07-qwen4exp-dense-dpp-checked-full-rows-qualification/README.md).

### Qwen3.8 Flash Next DP-2 rows-4096-only engine qualification

On the Radeon 8060S/gfx1151 host `55ea6c509d0b49eea8de7094a1023668`, the
production/BF16 route was measured in one tracked-clean process and one model
residency at commit `b59b2872068237631e869f09b25bf3976d8ec361`. The run covers
12 canonical cases plus 16 category-heldouts, one warmup, three counterbalanced
measurements per arm and 128 decode transitions. Admission is only rows=4096;
p512 and p1024 are zero-engagement controls.

| Prompt shape | Parent prefill tok/s | Candidate prefill tok/s | Candidate / parent | Parent decode tok/s | Candidate decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 294.748 | 294.777 | 1.000098x | 20.986 | 20.979 |
| 1024 | 321.450 | 321.377 | 0.999771x | 19.500 | 19.513 |
| 4096 | 324.521 | 325.134 | 1.001890x | 10.555 | 10.543 |

At p4096, all four canonical categories engage exactly 61 ordered pairs per
case. Cross-arm output IDs are exact and all 28 cases are deterministic. The
candidate's p4096 client-wall total is 0.999610x parent, but this small
complete-engine difference is not promoted as a model-wall win. The bounded
candidate remains opt-in/default-off; no unmeasured row or scope is inferred.

[Protocol, full artifact and decision](results/2026-10-06-qwen4exp-dp2-shared-cast/README.md).


On Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, the gfx1151
UD-Q4_K_XL production profile publishes existing F32 grouped norm and identical
staging F16 bytes in one kernel, then runs the padded HC-down GEMM. Admission
is exactly 4096 rows, K10240/N320, branches4/H2560, layers13–47 HC-down roles.
The immediate-use handoff borrows the session workspace and eliminates 70
staging casts per qualified prefill without adding device allocations.
Complete norm+cast+GEMM event timing over six natural cases/420 exact calls:

| Natural input | Parent owner ms | Publisher owner ms | Speedup |
| --- | ---: | ---: | ---: |
| code p512 | 57.277 | 54.074 | 1.059x |
| code p1024 | 93.045 | 99.133 | 0.939x |
| four categories p4096 | 358.844–360.867 | 326.934–328.139 | 1.096–1.104x |

The 1024-row screen is slower and is not integrated; 512/1024 and unmeasured
rows keep parent norm+cast. All outputs/input bytes and teardown pass; kernel
scratch is zero. Fourteen native canonical/heldout state cases are exact with
full KV, 2,520 candidate publisher/consumer calls, zero decode calls and zero
teardown allocations. The tracked-clean 12-case A/B gives a 1.0015x weighted
4096 prefill ratio (322.618→323.115 tok/s, +0.154%). Aggregate request wall
is 0.9970x, with a 2.77% general-English p4096 request regression. The measured
benefit is the bounded prefill operation, not an all-request or decode speedup.
The small engine prefill effect is within run variation (maximum within-arm
prefill CV 0.608%; one paired stratum 0.9999x).
[Protocol, samples and qualification artifact](results/2026-10-06-qwen4exp-norm-f16-publish/README.md).

### Qwen3.8 Flash Next padded dense-wide tail production route

On Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, UD-Q4_K_XL,
BF16 KV and chunk4096, the gfx1151 production profile selects a padded
F16-input Q8_0 HC-down leaf only at K10240/N320 and 512–4096 rows.
The same-host comparison uses all 12 canonical cases, one model residency
and three counterbalanced measurements per arm, with 128 decode transitions.

| Prompt tokens | Parent prefill tok/s | Padded prefill tok/s | Change |
| ---: | ---: | ---: | ---: |
| 512 | 291.581 | 294.602 | +1.036% |
| 1024 | 317.528 | 319.415 | +0.594% |
| 4096 | 324.275 | 325.719 | +0.445% |

All 12 cases improve prefill; all 72 measured trajectories are exact and
deterministic. Total client wall falls 493.851329→493.049429 s (−0.162%);
ten request cases improve, but Japanese 4K is 0.214% slower and mixed 512
is 0.279% slower. Decode by shape changes +0.018%/−0.089%/−0.200%; no
decode-speed or all-case request-wall claim follows.

The natural complete-GEMM owner improves 1.312–1.361x over six cases/420
exact input-preserving calls, with private scratch 92→0 B/lane and
spills 58→0. All 20 canonical/heldout full-logit/state/KV cases pass three
candidate repeats and clean teardown. Strict, Q4_K_M and peer backends
keep their preceding routes.
[Protocol, correctness and artifacts](results/2026-10-06-qwen4exp-dense-wide-padded-gate/README.md).

### Qwen3.8 Flash Next checked-index GDN production route

On Radeon 8060S host `55ea6c509d0b49eea8de7094a1023668`, UD-Q4_K_XL,
BF16 KV and chunk4096, the gfx1151 production profile selects checked
int32 indexing for the serial D128 GDN leaf at 2–4096 rows. A same-source,
same-residency A/B uses all 12 canonical cases and three counterbalanced
measurements per arm, with 128 decode transitions.

| Prompt tokens | Wide-index prefill tok/s | Checked-index prefill tok/s | Change |
| ---: | ---: | ---: | ---: |
| 512 | 291.658 | 292.093 | +0.149% |
| 1024 | 317.351 | 318.314 | +0.303% |
| 4096 | 324.199 | 324.936 | +0.227% |

All 72 measured trajectories are exact and deterministic. Natural-model GDN
owner timing improves 1.027–1.044x over six cases/216 exact calls; all 20
canonical/heldout full-logit/state/KV cases pass three candidate repeats and
leak-free teardown. Private scratch drops 36→28 bytes/lane; static VGPR
remains 256. Strict, Q4_K_M production and shapes outside the bound do not
select the checked-index leaf.

This is a qualified owner-time improvement with a small aggregate prefill
gain, not an all-case request-wall win. Japanese p512 prefill is 0.008% slower
(max within-arm prefill CV 0.629%); three request cases are slower, worst
mixed p512 at 0.546%. Both prefill order strata improve; decode is unchanged
and no decode-speed claim follows.
[Protocol and artifacts](results/2026-10-06-qwen4exp-gdn-narrow-index/README.md).
