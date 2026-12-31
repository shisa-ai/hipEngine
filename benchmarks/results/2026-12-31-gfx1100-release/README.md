# W7900 release measurements for 2026-12-31

On `epyc`, Radeon Pro W7900, ROCm 10.2.0, with `scripts/release_bench.py` ([setup](../../../docs/reference/THEROCK.md#w7900-release-benchmarks-on-rocm-102)). One request, 4,096 context, prefix cache off, 512 inputs and 128 decode steps. One warmup and three measured requests for each of four prompts. Medians in tok/s, compared with [v0.13.0](../2026-12-27-gfx1100-v0.13.0/README.md). The runs are separate, not paired.

All rows were measured in one clean checkout at `1cb4bd18016a143c2fbcebe118ce42d9974e24ef` with the Loom compiler installed; PARO uses per-segment attention. The compact artifact is [rates.json](rates.json).

| Configuration | Prefill: v0.13.0 → now | Decode: v0.13.0 → now | Data |
| --- | ---: | ---: | --- |
| `dense` | 794.8 → 775.2 (-2.5%) | 29.6 → 29.5 (-0.4%) | [rates.json](rates.json) |
| `denseud` | 712.8 → 708.1 (-0.7%) | 27.8 → 27.8 (-0.1%) | [rates.json](rates.json) |
| `moe` | 2107.0 → 2079.7 (-1.3%) | 92.0 → 91.2 (-0.9%) | [rates.json](rates.json) |
| `ud` | 2679.7 → 2684.9 (+0.2%) | 93.4 → 93.3 (-0.0%) | [rates.json](rates.json) |
| `ornith` | 2091.8 → 2067.4 (-1.2%) | 91.7 → 91.1 (-0.7%) | [rates.json](rates.json) |
| `gemma` | 3849.0 → 3837.8 (-0.3%) | 71.1 → 71.3 (+0.3%) | [rates.json](rates.json) |
| `q4` | 4147.4 → 4092.0 (-1.3%) | 103.0 → 113.5 (+10.2%) | [rates.json](rates.json) |
| `q4-mtp` | 3761.5 → 3169.3 (-15.7%) | 143.4 → 136.3 (-5.0%) | [rates.json](rates.json) |
| `paro` | 2481.1 → 2449.2 (-1.3%) | 101.0 → 100.9 (-0.1%) | [rates.json](rates.json) |
| `paro-mtp` | 1746.1 → 1772.9 (+1.5%) | 119.4 → 119.4 (-0.0%) | [rates.json](rates.json) |
| `packed` | 1507.0 → 1509.9 (+0.2%) | 53.6 → 53.5 (-0.1%) | [rates.json](rates.json) |
| `muse` | 1181.2 → 1168.2 (-1.1%) | 35.5 → 35.6 (+0.2%) | [rates.json](rates.json) |
| `int4` | 974.6 → 973.4 (-0.1%) | 31.2 → 31.2 (-0.0%) | [rates.json](rates.json) |
| `maple` | 1329.7 → 1295.0 (-2.6%) | 56.4 → 56.3 (-0.0%) | [rates.json](rates.json) |
| `packed-dspark` | 1405.2 → 1391.0 (-1.0%) | 46.7 → 46.5 (-0.6%) | [rates.json](rates.json) |
| `gemma-mtp` | 3864.9 → 3791.8 (-1.9%) | 135.3 → 129.3 (-4.5%) | [rates.json](rates.json) |
| `denseud_Q4_K_S` | 728.2 → 714.0 (-2.0%) | 26.0 → 25.9 (-0.7%) | [rates.json](rates.json) |
| `dense-mtp` | 746.1 → 729.2 (-2.3%) | 55.0 → 52.1 (-5.4%) | [rates.json](rates.json) |
| `denseud-mtp` | 662.4 → 656.1 (-1.0%) | 44.1 → 45.7 (+3.7%) | [rates.json](rates.json) |
| `ornith-mtp` | 1611.4 → 1638.7 (+1.7%) | 103.7 → 72.9 (-29.7%) | [rates.json](rates.json) |
| `denseud_Q4_K_S-mtp` | 670.5 → 665.3 (-0.8%) | 40.9 → 41.1 (+0.4%) | [rates.json](rates.json) |
| `tiny_Q4_K_M` | 3236.3 → 3199.9 (-1.1%) | 207.4 → 207.1 (-0.2%) | [rates.json](rates.json) |
| `tiny_Q8_0` | 9080.7 → 8968.5 (-1.2%) | 219.6 → 218.6 (-0.5%) | [rates.json](rates.json) |
| `tiny_Q4_1` | 3017.1 → 3007.5 (-0.3%) | 161.7 → 162.0 (+0.2%) | [rates.json](rates.json) |
| `tiny_UD-Q4_K_XL` | 3132.4 → 3120.0 (-0.4%) | 202.5 → 202.9 (+0.2%) | [rates.json](rates.json) |
| `ud_Q3_K_M` | 1420.8 → 1427.6 (+0.5%) | 88.7 → 88.8 (+0.2%) | [rates.json](rates.json) |
| `ud_Q4_K_S` | 2882.5 → 2843.7 (-1.3%) | 92.9 → 92.0 (-1.0%) | [rates.json](rates.json) |
| `q4_UD-IQ3_XXS` | 3426.9 → 3432.6 (+0.2%) | 110.8 → 123.5 (+11.5%) | [rates.json](rates.json) |
| `q4_UD-IQ3_XXS-mtp` | 3184.0 → 2751.5 (-13.6%) | 143.5 → 143.4 (-0.1%) | [rates.json](rates.json) |
| `nemo` | 1241.3 → 1235.2 (-0.5%) | 97.2 → 96.6 (-0.6%) | [rates.json](rates.json) |
| `nemo-mtp` | 1209.1 → 1211.6 (+0.2%) | 135.7 → 140.4 (+3.5%) | [rates.json](rates.json) |

`packed` is Inkling, `int4` is native Muse, `tiny` is Qwen3.5 0.8B, `dense` is Qwen3.8 27B, `moe` and `ud` are Qwen3.6 35B, `q4` is Qwen4 35B and `nemo` is NemoChonk Nano 95B.

Serving-load measurements at 128 output tokens are separate: [Qwen4 serving load](../2026-12-31-gfx1100-qwen4-serving/README.md).
