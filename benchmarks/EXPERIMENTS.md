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
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Explicit DSpark generation | Project one corrected draft row instead of two vocabulary projections | 18 prompts × 24 outputs, median of 3 suites 29.496 → 29.027 s, reverse 29.403 → 28.986 s; ordinary 12.228 s | pass (identical proposals and outputs, 267/414 accepted) | kept | [Protocol and control](../worklog/entries/20261212T045337.466634Z-lhl-inkling2-mini-62740b.md) |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Greedy decode | Capture final residual, norm, head and guarded argmax in graph | 47/575 prompts, 128 outputs, median of 3 warmed runs +0.263/+0.396% tok/s, reverse −0.005/+0.344% | pass (1,024 identical decisions, one four-byte download per step) | rejected (speed) | `scripts/inkling2_decode_bench.py` vs `4eb5833b9` |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Greedy decode | Device final residual and norm outside graph | 47/575 prompts, 128 outputs, median of 3 warmed runs −1.67/−1.35% tok/s, reverse −0.75/−0.15% | pass (1,024 identical decisions, one four-byte download per step) | rejected (speed) | `scripts/inkling2_decode_bench.py` vs `4eb5833b9` |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Short prefill | Device routing for two and three rows | Median first token ms 48.11 → 39.13 and 50.66 → 45.80; reverse 48.12 → 39.56 and 51.00 → 46.33. Eight rows slower, so wider blocks unchanged | pass (independent rows and production gate) | kept | `scripts/inkling2_decode_bench.py` vs `13e7efd1d`, [protocol](../worklog/entries/20261212T041257.486029Z-lhl-inkling2-mini-1556a3.md) |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Four-request generation | Share FP32 router and controller weights across 2–4 rows | Production cohort wall including prefill, median of 3 warmed runs 4156 → 3954 ms, reverse 4162 → 3983 ms | pass (bitwise GEMV, float64, identical IDs) | kept | `LLM.generate_detailed` with `PROMPTS` and `PARAMS` from `tests/test_gpu_inkling2_decode_rows.py` vs `df43e9d6e` |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Prepared decode | Physical FP16 KV with FP32 computation | 32K ms/token 61.978 → 131.650, reverse 61.265 → 131.940; also slower at 2K and 8K | pass (operator only) | rejected (speed) | `scripts/inkling2_decode_bench.py` vs `66032e899`, [depth and capacity table](../worklog/entries/20261212T033708.555105Z-lhl-inkling2-mini-65d61b.md) |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Sampling | Native full vocabulary after host softcap | 47/128 public generation including prefill, median of 3 warmed runs, ms/output 23.103 → 21.918, reverse 22.776 → 21.858 | pass (repeat and distribution; native seeds differ from host) | kept | `LLM.generate_detailed`, temperature .8, top_p .95, top_k 0, seed 71 vs `cc0864882` |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Sampling | Native bounded top-k after host softcap | Same protocol, ms/output 26.534 → 42.782, reverse 25.721 → 42.721 | pass | rejected (speed) | top_k 40 vs `cc0864882` |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Greedy decode | Reduce capped logits on device; return raw logits for host tie review | Production 47/575/2057 prompts, 128 output, 3 warmed repeats: +3.55/+3.36/+2.56% tok/s, reverse +2.98/+2.24/+1.87%. 47-token prompt: 846312 → 46084 bytes downloaded per step | pass (identical IDs, 2048 synthetic decisions) | kept | `scripts/inkling2_decode_bench.py` vs `ffa966cb2` |
| 2026-12-12 | Inkling 2 Mini / W7900 | Greedy selection | GPU `tanhf` softcap then device argmax vs NumPy, cap 30 | 202 of 2,048 synthetic near-tie IDs differed (positions 0 and 511, adjacent FP32 scores from `linspace(0.01,310,2048)`, padding excluded) | fail | rejected (quality) | `gemma4_logit_softcap_f32` + `gemma4_logit_argmax_f32` at `a2bd64dc9` |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Decode | Share FP32 weights across 1/4/8 rows. Warm graph effective GB/s (matrix bytes once) vs serial rocBLAS: 2304→128 193/47/23 → 229/193/140; 4608→64 149/38/20 → 182/158/112 | Production 47/575/2057 prompts, 128 output, 3 warmed repeats: +0.06/+0.59/+0.56% tok/s, reverse +0.82/+0.83/+0.61%. Small single-row effect; 112 calls per step | pass (bitwise rocBLAS including near ties, float64, identical greedy IDs) | kept | `scripts/inkling2_decode_bench.py` vs `bc8e33bb0` |
| 2026-12-12 | Inkling 2 Mini UD-Q4_K_M / W7900 | Decode | Group Q8_0 query, gate, key and value in one pack8 launch | Production 47/575/2057 prompts, 128 output, 3 warmed repeats: +3.50/+2.87/+2.88% tok/s, reverse +3.47/+3.11/+2.73% | pass (bitwise pack8, float64 reference, identical greedy IDs) | kept | `scripts/inkling2_decode_bench.py` vs `31ddda459` |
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
