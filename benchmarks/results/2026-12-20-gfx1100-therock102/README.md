# W7900 release speed measurements on TheRock 10.2

[Timings, commands and loaded libraries](rates.json) · [Setup and runner](../../../docs/reference/THEROCK.md#w7900-release-benchmarks-on-rocm-102) · [Earlier measurements](../2026-12-20-gfx1100-release/README.md)

On `epyc`, revision `29aa4364a1`, one warmup and three measured requests per category, 512 inputs and 128 decode steps. Medians in tok/s across code, English, Japanese and mixed prompts. Changes compare separate runs, not controlled compiler effects. PARO uses per-segment attention. Draft acceptance varies by category. Qwen4 MTP includes one slow measured prefill after warmup. Muse INT4 used the shared Muse timing path rather than the earlier `extra.py` wrapper.

Use `scripts/release_bench.py --list --output /tmp/results` to map keys to checkpoints. `packed` is Inkling, `int4` is native Muse, `tiny` is Qwen3.5 0.8B, `dense` is Qwen3.8 27B and `moe` / `ud` are Qwen3.6 35B.

| Configuration | Prefill: old → new | Decode: old → new |
| --- | ---: | ---: |
| `dense` | 528.6 → 545.5 (+3.2%) | 29.1 → 29.3 (+0.7%) |
| `denseud` | 644.4 → 660.0 (+2.4%) | 26.9 → 27.4 (+1.8%) |
| `moe` | 1086.3 → 1140.3 (+5.0%) | 88.5 → 88.7 (+0.2%) |
| `ud` | 2004.7 → 1990.2 (-0.7%) | 90.0 → 90.5 (+0.6%) |
| `ornith` | 1091.6 → 1128.4 (+3.4%) | 88.8 → 88.4 (-0.5%) |
| `gemma` | 3803.3 → 4027.4 (+5.9%) | 55.2 → 55.4 (+0.2%) |
| `q4` | 2831.9 → 2859.3 (+1.0%) | 98.2 → 97.1 (-1.1%) |
| `q4-mtp` | 2608.5 → 2648.7 (+1.5%) | 124.7 → 122.1 (-2.1%) |
| `paro` | 2444.8 → 2461.7 (+0.7%) | 101.4 → 100.5 (-0.9%) |
| `paro-mtp` | 1737.3 → 1738.6 (+0.1%) | 117.4 → 115.2 (-1.9%) |
| `packed` | 1502.9 → 1500.5 (-0.2%) | 53.2 → 53.2 (-0.1%) |
| `muse` | 1125.3 → 1157.9 (+2.9%) | 35.5 → 35.5 (+0.0%) |
| `int4` | 996.5 → 964.6 (-3.2%) | 31.8 → 25.7 (-19.2%) |
| `maple` | 1374.7 → 1307.7 (-4.9%) | 57.2 → 56.2 (-1.7%) |
| `packed-dspark` | 1402.4 → 1383.4 (-1.4%) | 46.5 → 46.0 (-1.1%) |
| `denseud_Q4_K_S` | 692.7 | 25.7 |
| `dense-mtp` | 511.1 → 517.5 (+1.3%) | 51.2 → 49.9 (-2.5%) |
| `denseud-mtp` | 608.8 → 621.7 (+2.1%) | 44.0 → 47.1 (+7.2%) |
| `ornith-mtp` | 948.2 → 980.7 (+3.4%) | 105.8 → 103.8 (-1.9%) |
| `denseud_Q4_K_S-mtp` | 649.3 | 41.6 |
| `tiny_Q4_K_M` | 3005.5 → 3114.1 (+3.6%) | 195.9 → 193.7 (-1.1%) |
| `tiny_Q8_0` | 10228.5 → 8607.5 (-15.8%) | 201.6 → 203.4 (+0.9%) |
| `tiny_Q4_1` | 2967.2 → 2884.8 (-2.8%) | 152.1 → 153.4 (+0.9%) |
| `tiny_UD-Q4_K_XL` | 2936.7 → 2977.9 (+1.4%) | 192.1 → 190.0 (-1.1%) |
| `ud_Q3_K_M` | 1189.1 | 86.1 |
| `ud_Q4_K_S` | 2099.1 | 89.5 |
