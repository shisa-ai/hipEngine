# W7900 release measurements for 2026-12-31

On `epyc`, Radeon Pro W7900, ROCm 10.2.0, with `scripts/release_bench.py` ([setup](../../../docs/reference/THEROCK.md#w7900-release-benchmarks-on-rocm-102)). One request, 4,096 context, prefix cache off, 512 inputs and 128 decode steps. One warmup and three measured requests for each of four prompts. Medians in tok/s, compared with [v0.13.0](../2026-12-27-gfx1100-v0.13.0/README.md). The runs are separate, not paired.

All rows were measured in one clean checkout at `1cd290564e2a35491c5214677988a18d18d59515` with the Loom compiler installed; PARO uses per-segment attention. The compact artifact is [rates.json](rates.json).

| Configuration | Prefill: v0.13.0 → now | Decode: v0.13.0 → now | Data |
| --- | ---: | ---: | --- |
| `dense` | 794.8 → 774.1 (-2.6%) | 29.6 → 29.5 (-0.4%) | [rates.json](rates.json) |
| `denseud` | 712.8 → 706.3 (-0.9%) | 27.8 → 27.7 (-0.2%) | [rates.json](rates.json) |
| `moe` | 2107.0 → 2076.0 (-1.5%) | 92.0 → 91.1 (-1.0%) | [rates.json](rates.json) |
| `ud` | 2679.7 → 2679.7 (-0.0%) | 93.4 → 93.3 (-0.1%) | [rates.json](rates.json) |
| `ornith` | 2091.8 → 2058.5 (-1.6%) | 91.7 → 91.0 (-0.8%) | [rates.json](rates.json) |
| `gemma` | 3849.0 → 3830.7 (-0.5%) | 71.1 → 71.4 (+0.4%) | [rates.json](rates.json) |
| `q4` | 4147.4 → 4118.0 (-0.7%) | 103.0 → 113.4 (+10.1%) | [rates.json](rates.json) |
| `q4-mtp` | 3761.5 → 3208.0 (-14.7%) | 143.4 → 138.2 (-3.7%) | [rates.json](rates.json) |
| `paro` | 2481.1 → 2455.5 (-1.0%) | 101.0 → 106.2 (+5.2%) | [rates.json](rates.json) |
| `paro-mtp` | 1746.1 → 1790.4 (+2.5%) | 119.4 → 120.5 (+0.9%) | [rates.json](rates.json) |
| `packed` | 1507.0 → 1506.8 (-0.0%) | 53.6 → 53.6 (+0.0%) | [rates.json](rates.json) |
| `muse` | 1181.2 → 1158.7 (-1.9%) | 35.5 → 35.5 (-0.1%) | [rates.json](rates.json) |
| `int4` | 974.6 → 971.3 (-0.3%) | 31.2 → 31.2 (-0.0%) | [rates.json](rates.json) |
| `maple` | 1329.7 → 1302.0 (-2.1%) | 56.4 → 56.3 (-0.1%) | [rates.json](rates.json) |
| `packed-dspark` | 1405.2 → 1395.6 (-0.7%) | 46.7 → 50.8 (+8.6%) | [rates.json](rates.json) |
| `gemma-mtp` | 3864.9 → 3893.5 (+0.7%) | 135.3 → 158.6 (+17.2%) | [rates.json](rates.json) |
| `denseud_Q4_K_S` | 728.2 → 712.5 (-2.2%) | 26.0 → 25.8 (-0.7%) | [rates.json](rates.json) |
| `dense-mtp` | 746.1 → 735.4 (-1.4%) | 55.0 → 53.7 (-2.5%) | [rates.json](rates.json) |
| `denseud-mtp` | 662.4 → 656.1 (-0.9%) | 44.1 → 46.0 (+4.5%) | [rates.json](rates.json) |
| `ornith-mtp` | 1611.4 → 1620.5 (+0.6%) | 103.7 → 72.9 (-29.7%) | [rates.json](rates.json) |
| `denseud_Q4_K_S-mtp` | 670.5 → 668.0 (-0.4%) | 40.9 → 41.5 (+1.3%) | [rates.json](rates.json) |
| `tiny_Q4_K_M` | 3236.3 → 3195.2 (-1.3%) | 207.4 → 207.0 (-0.2%) | [rates.json](rates.json) |
| `tiny_Q8_0` | 9080.7 → 9031.4 (-0.5%) | 219.6 → 218.2 (-0.6%) | [rates.json](rates.json) |
| `tiny_Q4_1` | 3017.1 → 2988.7 (-0.9%) | 161.7 → 161.7 (-0.0%) | [rates.json](rates.json) |
| `tiny_UD-Q4_K_XL` | 3132.4 → 3109.6 (-0.7%) | 202.5 → 202.8 (+0.1%) | [rates.json](rates.json) |
| `ud_Q3_K_M` | 1420.8 → 1421.3 (+0.0%) | 88.7 → 88.9 (+0.3%) | [rates.json](rates.json) |
| `ud_Q4_K_S` | 2882.5 → 2836.5 (-1.6%) | 92.9 → 92.0 (-1.0%) | [rates.json](rates.json) |
| `q4_UD-IQ3_XXS` | 3426.9 → 3426.8 (-0.0%) | 110.8 → 123.3 (+11.3%) | [rates.json](rates.json) |
| `q4_UD-IQ3_XXS-mtp` | 3184.0 → 2752.3 (-13.6%) | 143.5 → 132.1 (-7.9%) | [rates.json](rates.json) |
| `nemo` | 1241.3 → 1234.3 (-0.6%) | 97.2 → 96.5 (-0.7%) | [rates.json](rates.json) |
| `nemo-mtp` | 1209.1 → 1210.1 (+0.1%) | 135.7 → 140.6 (+3.6%) | [rates.json](rates.json) |

`packed` is Inkling, `int4` is native Muse, `tiny` is Qwen3.5 0.8B, `dense` is Qwen3.8 27B, `moe` and `ud` are Qwen3.6 35B, `q4` is Qwen4 35B and `nemo` is NemoChonk Nano 95B.

Serving-load measurements at 128 output tokens are separate: [Qwen4 serving load](../2026-12-31-gfx1100-qwen4-serving/README.md).
