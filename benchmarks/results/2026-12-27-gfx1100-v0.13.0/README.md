# W7900 release measurements for v0.13.0

On `epyc`, Radeon Pro W7900, ROCm 10.2.0, with `scripts/release_bench.py` ([setup](../../../docs/reference/THEROCK.md#w7900-release-benchmarks-on-rocm-102)). One request, 4,096 context, prefix cache off, 512 inputs and 128 decode steps. One warmup and three measured requests for each of four prompts. Medians in tok/s, compared with [v0.10.0](../2026-12-20-gfx1100-therock102/README.md). The runs are separate, not paired.

The rows come from four revisions, because the runs found two faults that were then fixed and Gemma MTP was added last: a `45e1b83fb3`, b `8232f3f047`, c `af447f0fa7`, d `0265899c0b`. PARO uses per-segment attention.

| Configuration | Prefill: v0.10.0 → now | Decode: v0.10.0 → now | Data |
| --- | ---: | ---: | --- |
| `dense` | 545.5 → 794.8 (+45.7%) | 29.3 → 29.6 (+1.0%) | [b](rates-b.json) |
| `denseud` | 660.0 → 712.8 (+8.0%) | 27.4 → 27.8 (+1.5%) | [b](rates-b.json) |
| `moe` | 1140.3 → 2107.0 (+84.8%) | 88.7 → 92.0 (+3.8%) | [a](rates-a.json) |
| `ud` | 1990.2 → 2679.7 (+34.6%) | 90.5 → 93.4 (+3.1%) | [a](rates-a.json) |
| `ornith` | 1128.4 → 2091.8 (+85.4%) | 88.4 → 91.7 (+3.8%) | [a](rates-a.json) |
| `gemma` | 4027.4 → 3849.0 (-4.4%) | 55.4 → 71.1 (+28.5%) | [a](rates-a.json) |
| `q4` | 2859.3 → 4147.4 (+45.1%) | 97.1 → 103.0 (+6.1%) | [c](rates-c.json) |
| `q4-mtp` | 2648.7 → 3761.5 (+42.0%) | 122.1 → 143.4 (+17.5%) | [c](rates-c.json) |
| `paro` | 2461.7 → 2481.1 (+0.8%) | 100.5 → 101.0 (+0.4%) | [a](rates-a.json) |
| `paro-mtp` | 1738.6 → 1746.1 (+0.4%) | 115.2 → 119.4 (+3.7%) | [a](rates-a.json) |
| `packed` | 1500.5 → 1507.0 (+0.4%) | 53.2 → 53.6 (+0.8%) | [a](rates-a.json) |
| `muse` | 1157.9 → 1181.2 (+2.0%) | 35.5 → 35.5 (-0.0%) | [a](rates-a.json) |
| `int4` | 964.6 → 974.6 (+1.0%) | 25.7 → 31.2 (+21.7%) | [a](rates-a.json) |
| `maple` | 1307.7 → 1329.7 (+1.7%) | 56.2 → 56.4 (+0.3%) | [a](rates-a.json) |
| `packed-dspark` | 1383.4 → 1405.2 (+1.6%) | 46.0 → 46.7 (+1.7%) | [a](rates-a.json) |
| `denseud_Q4_K_S` | 692.7 → 728.2 (+5.1%) | 25.7 → 26.0 (+1.3%) | [b](rates-b.json) |
| `dense-mtp` | 517.5 → 746.1 (+44.2%) | 49.9 → 55.0 (+10.3%) | [b](rates-b.json) |
| `denseud-mtp` | 621.7 → 662.4 (+6.5%) | 47.1 → 44.1 (-6.6%) | [b](rates-b.json) |
| `ornith-mtp` | 980.7 → 1611.4 (+64.3%) | 103.8 → 103.7 (-0.1%) | [a](rates-a.json) |
| `denseud_Q4_K_S-mtp` | 649.3 → 670.5 (+3.3%) | 41.6 → 40.9 (-1.6%) | [b](rates-b.json) |
| `tiny_Q4_K_M` | 3114.1 → 3236.3 (+3.9%) | 193.7 → 207.4 (+7.1%) | [a](rates-a.json) |
| `tiny_Q8_0` | 8607.5 → 9080.7 (+5.5%) | 203.4 → 219.6 (+8.0%) | [a](rates-a.json) |
| `tiny_Q4_1` | 2884.8 → 3017.1 (+4.6%) | 153.4 → 161.7 (+5.4%) | [a](rates-a.json) |
| `tiny_UD-Q4_K_XL` | 2977.9 → 3132.4 (+5.2%) | 190.0 → 202.5 (+6.6%) | [a](rates-a.json) |
| `ud_Q3_K_M` | 1189.1 → 1420.8 (+19.5%) | 86.1 → 88.7 (+3.0%) | [a](rates-a.json) |
| `ud_Q4_K_S` | 2099.1 → 2882.5 (+37.3%) | 89.5 → 92.9 (+3.8%) | [a](rates-a.json) |
| `gemma-mtp` | 3864.9 | 135.3 | [d](rates-d.json) |
| `nemo` | 1241.3 | 97.2 | [b](rates-b.json) |
| `nemo-mtp` | 1209.1 | 135.7 | [b](rates-b.json) |
| `q4_UD-IQ3_XXS` | 3426.9 | 110.8 | [c](rates-c.json) |
| `q4_UD-IQ3_XXS-mtp` | 3184.0 | 143.5 | [c](rates-c.json) |

`packed` is Inkling, `int4` is native Muse, `tiny` is Qwen3.5 0.8B, `dense` is Qwen3.8 27B, `moe` and `ud` are Qwen3.6 35B, `q4` is Qwen4 35B and `nemo` is NemoChonk Nano 95B.

- **Qwen4 needs Loom.** Without the optional `loom-compile`, `q4` measured 3,024 prefill and 123 MTP decode. The v0.10.0 rows were also measured without it, so their change includes Loom.
- **Qwen3.8 `UD-Q4_K_M` and `UD-Q4_K_S` MTP decode is still below v0.10.0.** A confident draft now has five tokens. Checking them used a slow kernel, at 35.7 and 32.3 tok/s, until `49546f6e5d`. A cycle still costs 17% more than with three tokens and saves about 10% of the cycles.
- **Gemma MTP** uses the `Q8_0` assistant head with up to four drafts. The earlier 120.2 tok/s timed whole requests on 18 other prompts.
- **NemoChonk rates here exceed its [18-prompt battery](../../../docs/campaigns/RADEON-ENGINE-OPTIMIZATION.md#original-nemochonk-nano-95b-a7b-preview)** (123 with MTP, 100 plain), probably because each prompt repeats and its experts are already on the card. [Quality gate](nemochonk-quality.json) at `dd642f974d`: +0.0009 ± 0.0045 nats/token over 52 texts, all 16 retrieval answers right.
