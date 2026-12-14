# Experiments

One row per optimization candidate, kept or not, newest first. This is the
only record a rejected or neutral experiment needs: no JSON artifact, no
worklog entry, no README or CHANGELOG edit. Grep here before trying a
mechanism. See [`../docs/OPTIMIZATION.md`](../docs/OPTIMIZATION.md) §6.

Columns: **Gate** is the operator-gate result (`pass`, `fail`, or `n/a`).
**Decision** is `kept` (with the profile it landed in), `rejected (speed)`,
`rejected (quality)`, or `re-screen`. `re-screen` marks a candidate rejected only by the strict-relative
KL gate retired on 2026-12-11. It is worth re-running under the current gate.

| Date | Model / host | Stage | Mechanism | Measured | Gate | Decision | Ref |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-15 | Qwen4-35B-A3B / 8060S | MTP target verifier | Disable routed F16 experts only during three-row verification on forced AR prefixes | Median of prompt medians 38.26 → 46.35 ms per triple; serial body with batched head 54.96 ms in separate replay | 11 → 9 mismatches in 555 rows, serial body with batched head 0 | rejected | `efe422bb8`, `verify_target_block_state_rows` vs `verify_target_block_serial_exact` |
| 2026-12-15 | Qwen4-35B-A3B / 8060S | MTP decode | Fast Q8 sidecar, budgets 1/2/3 vs compact AR, 10 prompts × 2 repeats × 128 tokens | Whole-request 0.940/1.021/1.001× AR; budget 2 verifier 81% of wall time | 1/10 prompts identical to AR at every budget; stable across repeats | rejected (parity) | `scripts/qwen4exp_mtp_inprocess_bench.py` at `29c6988b4` |
| 2026-12-15 | Qwen4-35B-A3B / 8060S | Dense and sparse attention | 16-head WMMA only for chunks ≥512 rows | `code-p4096` 1998.63 → 1517.68 ms (+31.69% throughput, 7 controls / 6 candidates), decode 47.223 → 47.231 tok/s | mean ΔNLL −0.00441, mixed_ja_en +0.01286, 16/16 retrieval, 3 repeats | kept (fast) | `scripts/quality_gate.py --candidate fast --reference strict --repeats 3` |
| 2026-12-15 | Qwen4-35B-A3B / 8060S | Dense and sparse attention | Pack 4 queries × 8 heads per KV head in two WMMA tiles | `code-p4096` 1996.23 → 1520.06 ms (+31.33% throughput, 7 controls / 6 candidates), decode 47.240 → 47.248 tok/s | 14 float64 reference cases passed; mixed_ja_en ΔNLL +0.02445 exceeds +0.02 | rejected (all lengths) | `scripts/quality_gate.py --candidate fast --reference strict --repeats 3` |
| 2026-12-15 | Qwen4-35B-A3B / 8060S | Indexer prefill | F16 WMMA for BF16 K2048 N128/512, 512–4096 rows, on top of wide PLE | `code-p4096` 2061.41 → 1998.36 ms (+3.16% throughput, 7 controls / 6 candidates), decode 47.239 → 47.251 tok/s | pass (relative L2 < 2.20e-4; greedy hashes differ between arms) | kept (fast) | `tests/test_unit_qwen4_exp_profiles.py::test_bf16_wmma_is_scoped_to_fast_ple_and_indexer_shapes` |
| 2026-12-15 | Qwen4-35B-A3B / 8060S | PLE prefill | F16 WMMA for wide BF16 K2048 N2048/8192, keep narrow indexers exact | `code-p4096` 2142.93 → 2056.52 ms (+4.20% throughput, 7 controls / 6 candidates), decode 47.235 → 47.228 tok/s | pass (relative L2 ≤ 2.09e-4; greedy hashes differ between arms) | kept (fast) | `bffedd223` |
| 2026-12-15 | Qwen4-35B-A3B / 8060S | Hyper-connection down prefill | Cover all 256 outputs in one F16 tile (256×64 instead of 128×128, K=8192) | `code-p4096` median 2142.95 → 2156.33 ms (+0.62%, 7 controls / 6 candidates); 80 launches at 4089 rows took 116.02 → 124.56 ms | pass (bit-identical to parent, max relative L2 1.08e-5 vs float64) | rejected (speed) | `bc4d4fbcd`, shape specialization inspired by Gufo `9cad139` |
| 2026-12-12 | Qwen4-35B-A3B / 8060S | MTP decode | Q8 MTP sidecar, budget 3, production plan | overall 0.90x AR (code 1.15x, general_en 0.88x, general_ja 0.68x, mixed_ja_en 0.84x); acceptance 53.6%; 3/10 outputs identical to AR | n/a | rejected (speed); re-screen with a Q4 sidecar | `benchmarks/results/2026-12-12-gfx1151-qwen4-35b-mtp-economics.json` |
| 2026-12-11 | Qwen4-35B-A3B / 8060S | Whole prefill + decode | Production plan: UD lane with the strict F32 dense projection (dense F16 rolled back); GDN rowsplit prefill and decode kept | prefill 1,746-1,852 (3.5-3.7x strict), decode 44.3-46.9; gate mean ΔNLL -0.0044, mixed_ja_en +0.0129, retrieval 16/16 | pass (model-quality) | kept (production) | `benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-dense-f16.json` |
| 2026-12-11 | Qwen4-35B-A3B / 8060S | GDN prefill | Roll the tiled rowsplit prefill back to strict (dense F16 and rowsplit decode kept) | prefill 716-737 vs 1,925-2,015 tok/s (about 62% slower); gate mixed_ja_en +0.0185 | pass (model-quality) | rejected (speed) | `benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-gdn-prefill.json` |
| 2026-12-11 | Qwen4-35B-A3B / 8060S | Whole prefill + decode | Flash-Next UD production lane on the Qwen4 strict plan (routed F16 experts, WMMA QSA prefill, F16 router, dense-wide, F16 dense GEMM, row-split GDN) | prefill 3.0-3.6x strict (1,451-1,839 tok/s), decode +2-4%; gold NLL -0.0032 overall, mixed_ja_en +0.028 | n/a (Flash-Next kernels) | kept (fast); production withheld on the mixed_ja_en category | `benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate.json` |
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
| 2026-12-04 | Qwen4-35B-A3B / 8060S | Routed experts prefill | Flash-Next routed F16 WMMA | faster (not quantified); now part of the 2026-12-11 UD lane row | n/a | kept (fast) | `qwen4-35b-a3b@921e1fd90` |
