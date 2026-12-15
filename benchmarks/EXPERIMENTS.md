# Experiments

One row per optimization candidate, kept or not, newest first. This is the
only record a rejected or neutral experiment needs: no JSON artifact, no
worklog entry, no README or CHANGELOG edit. Grep here before trying a
mechanism. See [`../docs/OPTIMIZATION.md`](../docs/OPTIMIZATION.md) §6.

Columns: **Gate** is the operator-gate result (`pass`, `fail`, or `n/a`).
**Decision** is `kept`, `rejected (speed)`, `rejected (quality)`, or
`re-screen`. `re-screen` marks a candidate rejected only by the strict-relative
KL gate retired on 2026-12-11. It is worth re-running under the current gate.

| Date | Model / host | Stage | Mechanism | Measured | Gate | Decision | Ref |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Prefill scores | Tile query and key products with FP16 WMMA and FP32 accumulation | p8192, 129 outputs: 197.77 → 232.71 prefill tok/s | pass (relative L2 < 2.99e-4) | kept in fast | [comparison](../worklog/entries/20261215T163336.203750Z-lhl-hy4-score-wmma-18ac8e.md) |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Prefill values | Pack latent values and probabilities for FP16 WMMA with FP32 accumulation | p8192, 129 outputs: 153.28 → 197.55 prefill tok/s | pass (relative L2 ≤ 2.99e-4) | kept in fast | [comparison](../worklog/entries/20261215T160551.889465Z-lhl-hy4-value-wmma-a411fe.md) |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Query and key rotation | Write the cache key in one extra query block | p512, 33 outputs: 16.341 → 16.416 tok/s | pass (bitwise identical, sparse boundary) | kept | [comparison](../worklog/entries/20261215T071937.117914Z-lhl-hy4-query-key-23efc1.md) |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Router projection | Read the singleton FP32 activation directly instead of staging it | p512, 33 outputs: 16.365 → 16.367 tok/s; projection 1.742 → 1.753 ms | pass (bitwise identical) | rejected (speed) | `decode.Gv5KJ5Ea` |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Expert routing | Merge wave-local top-16 lists across 512 experts | p512, 33 outputs: 16.222 → 16.342 tok/s | pass (identical IDs and weights) | kept | [comparison](../worklog/entries/20261215T053020.623528Z-lhl-hy4-routing-4e109c.md) |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Stream mixing | Reuse four residual streams and parallelize gate weights | p512, 33 outputs: 16.140 → 16.260 tok/s | pass (bitwise identical, shared post buffer) | kept | [comparison](../worklog/entries/20261215T045903.888884Z-lhl-hy4-gate-e1f24f.md) |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Decode attention | Skip masks when the ring fits the window exactly | p512, 33 outputs: 15.906 → 16.115 tok/s | pass (bitwise identical, sparse boundary) | kept | [comparison](../worklog/entries/20261215T044719.718587Z-lhl-hy4-ring-098411.md) |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Dense Q8 decode | Convert up to 1,536 activations inside each projection block | p512, 33 outputs: 15.917 → 15.759 tok/s across four prompts, alternating order | pass (identical IDs, relative L2 below 1.57e-7) | rejected (speed) | `decode.4OshdPJw` |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Decode quality | Scale dense activations per 16 inputs rather than 32 | Mixed ΔNLL +0.01916; p512 default 13.736 → 15.924 tok/s, below experimental 15.963 | pass | rejected (speed) as standalone optimization | [qualification](../worklog/entries/20261215T000636.740535Z-lhl-hy4-halfwave-8a1bfa.md) |
| 2026-12-15 | Hy4 Flash Q4_K_M / 8060S | Decode promotion | Combine Q8 and Q4_K signed activation projections | ΔNLL +0.003295 overall, +0.022102 mixed Japanese/English; retrieval 16/16 | fail (category limit +0.020) | withheld | [gate](results/2026-12-15-gfx1151-hy4-decode-quality.json) |
| 2026-12-14 | Hy4 Flash Q4_K_M / 8060S | Routed Q4_K decode | Fuse gate/up projections and SwiGLU in `fast` | p512, 33 outputs: 15.646 → 15.960 tok/s; prefill 260.86 → 260.94 | pass (exact activation and output IDs) | kept | [comparison](../worklog/entries/20261214T231205.378701Z-lhl-hy4-fused-routes-46955a.md) |
| 2026-12-14 | Hy4 Flash Q4_K_M / 8060S | Decode attention | Parallel exponentials and fully visible key specialization | 33 outputs: p512 15.48 → 15.60 tok/s; p2048 14.60 → 14.87 | pass (bit-exact, sparse boundary) | kept | [comparison](../worklog/entries/20261214T225950.230370Z-lhl-hy4-attention-51d524.md) |
| 2026-12-14 | Hy4 Flash Q4_K_M / 8060S | Dense Q8 decode | Share activation conversion and grid across projection pairs | p512, 33 outputs: 15.32 → 15.48 tok/s; prefill 261.70 → 261.63 | pass (exact projection and output IDs) | kept | [comparison](../worklog/entries/20261214T225048.447253Z-lhl-hy4-pair-34d39c.md) |
| 2026-12-14 | Hy4 Flash Q4_K_M / 8060S | Dense Q8 decode | Store scales after all codes in each panel | p512, 33 outputs: 15.21 → 15.34 tok/s; prefill 261.89 → 262.32 | pass (identical output IDs, relative L2 below 1.38e-7) | kept | [comparison](../worklog/entries/20261214T224026.772537Z-lhl-hy4-panel-layout-76677e.md) |
| 2026-12-14 | Hy4 Flash Q4_K_M / 8060S | Sparse attention | Rank completed groups and gather keys on device | p2048, 33 outputs: 6.03 → 14.38 tok/s; prefill 26.69 → 199.47; first difference at output 31 | pass (selection, mask and gather) | kept | [comparison](../worklog/entries/20261214T200526.122507Z-lhl-hy4-device-sparse-badc1d.md) |
| 2026-12-14 | Hy4 Flash Q4_K_M / 8060S | Routed Q4_K decode | Signed dot products on raw weights in `fast` | p512, 33 outputs: 14.87 → 15.24 tok/s; prefill 262.54 → 262.94 | pass (relative L2 below 8.64e-8) | kept | [comparison](../worklog/entries/20261214T195814.858222Z-lhl-hy4-routed-dot-80d801.md) |
| 2026-12-14 | Hy4 Flash Q4_K_M / 8060S | Dense Q8 decode | Reuse packed panels for signed integer dot products in `fast` | p512, 33 outputs: 13.63 → 14.89 tok/s; prefill 263.19 → 263.34 | pass (relative L2 1.38e-7 or less) | kept | [comparison](../worklog/entries/20261214T194213.891152Z-lhl-hy4-decode-panel-d0eaf2.md) |
| 2026-12-13 | Hy4 Flash Q4_K_M / 8060S | Device prefill | Promote the four `fast` changes together to `production` | ΔNLL +0.00196 nats/token vs strict; retrieval 16/16; three identical repeats | pass | kept | [decision](../worklog/entries/20261213T231213.106488Z-lhl-hy4-production-95208e.md) |
| 2026-12-13 | Hy4 Flash Q4_K_M / 8060S | Routed Q4_K prefill | One FP16 activation component in `fast` | p512 228.64 → 263.69 tok/s; reverse order 263.13 | pass (rel L2 5.60e-4) | kept | [comparison](../worklog/entries/20261213T130233.341460Z-lhl-hy4-single-expert-0dd087.md) |
| 2026-12-13 | Hy4 Flash Q4_K_M / 8060S | Attention scores | FP16 operands with FP32 accumulation and output in `fast` | p512 220.07 → 228.64 tok/s; reverse order 228.27 | pass (rel L2 2.99e-4) | kept | [comparison](../worklog/entries/20261213T124905.040281Z-lhl-hy4-half-score-0f4be6.md) |
| 2026-12-13 | Hy4 Flash Q4_K_M / 8060S | Per-head Q8 prefill | Single-plane int8 activations in `fast` | p512 213.96 → 220.07 tok/s; reverse order 219.64 | pass (rel L2 8.23e-8) | kept | [comparison](../worklog/entries/20261213T123700.520756Z-lhl-hy4-head-single-e6729d.md) |
| 2026-12-13 | Hy4 Flash Q4_K_M / 8060S | Dense Q8 prefill | One int8 activation plane per 32 inputs in `fast` | p512 172.72 → 213.37 tok/s; decode 13.65 → 13.64 | pass (rel L2 1.78e-7) | kept | [comparison](../worklog/entries/20261213T122204.962356Z-lhl-hy4-single-panel-4fd7be.md) |
| 2026-12-05 | Qwen4-35B-A3B / 8060S | Recurrence (GDN) prefill | Four-lane FP32 split of each state column | GDN kernel −25% (19.3 → 14.4 ms); 4K prefill −1.6% | pass (rel L2 2.9e-7) | re-screen | `qwen4-35b-a3b@cd86b0e2d` |
| 2026-12-05 | Qwen4-35B-A3B / 8060S | Gated-residual up prefill | Rank-256 integer WMMA | 4K prefill −6.5% | n/a | re-screen | `qwen4-35b-a3b@f757b68e7` |
| 2026-12-05 | Qwen4-35B-A3B / 8060S | Expert down (Q6_K) prefill | Block-local FP16 accumulation every 64 inputs | kernel 23.2 → 9.6 ms; 4K prefill −4.5% | n/a | re-screen | `qwen4-35b-a3b@4c3d7ff43` |
| 2026-12-05 | Qwen4-35B-A3B / 8060S | Dense attention prefill | Existing tiled flash path on the 16-head dense portion | 378 vs 310 ms (slower) | n/a | rejected (speed) | `qwen4-35b-a3b` worklog `…-81b5e0` |
| 2026-12-05 | Qwen4-35B-A3B / 8060S | Dense Q8 prefill | Integer Q8 on recurrent QKV / full-attention Q only | 4K prefill −3.1% / −1.2% | n/a | re-screen | `qwen4-35b-a3b` worklog `…-13ccb5` |
| 2026-12-04 | Qwen4-35B-A3B / 8060S | Dense Q8 prefill | FP16 rocBLAS with on-the-fly dequant | 4K prefill −2.7 to −2.9% | n/a | re-screen | `qwen4-35b-a3b@a8356c89a` |
| 2026-12-04 | Qwen4-35B-A3B / 8060S | Dense Q8 prefill | 3-plane, 4-plane and compensated integer (largest shape only) | −0.38 s at 4K | n/a | re-screen | `qwen4-35b-a3b@d87183c70` |
| 2026-12-04 | Qwen4-35B-A3B / 8060S | Dense Q8 prefill | In-kernel integer matrix path (IU8) | 4K prefill 10.91 → 9.86 s | n/a | re-screen | `qwen4-35b-a3b@90b9245df` |
| 2026-12-04 | Qwen4-35B-A3B / 8060S | Dense Q8 prefill | LDS-staged FP32 | neutral | n/a | rejected (speed) | `qwen4-35b-a3b@90b9245df` |
| 2026-12-04 | Qwen4-35B-A3B / 8060S | Dense Q8 + recurrence prefill | Flash-Next dense-wide Q8; tiled recurrence | faster (not quantified) | n/a | re-screen | `qwen4-35b-a3b@464615429` |
| 2026-12-04 | Qwen4-35B-A3B / 8060S | Routed experts prefill | Flash-Next routed F16 WMMA | faster (not quantified) | n/a | re-screen | `qwen4-35b-a3b@921e1fd90` |
