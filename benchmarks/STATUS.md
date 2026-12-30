# Benchmark status

Snapshot `2cc24e917` · [Scoreboard](README.md) · Live summary: `python3 scripts/bench_status.py`

Refresh means relevant code changed, not that throughput fell. Review shared changes before rerunning. Unknown means the measured commit was unavailable in the snapshot history. For live paths, run `python3 scripts/bench_status.py --model NAME --explain`.

Rates are median tokens/s. A dash means unmeasured. Speculative runs use provider-specific timing and are not paired speedups. Release is the first recorded tag containing the measured commit.

## gfx1100 · epyc · ROCm 10.2.0 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 3,849.0 | 71.1 |  2026-12-27 | unreleased | `45e1b83fb` | REVIEW | [gemma](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | MTP | 3,864.9 | 135.3 |  2026-12-27 | unreleased | `0265899c0` | UNCHANGED | [gemma-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-d.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 1,507.0 | 53.6 |  2026-12-27 | unreleased | `45e1b83fb` | REVIEW | [packed](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | DSpark | 1,405.2 | 46.7 |  2026-12-27 | unreleased | `45e1b83fb` | REVIEW | [packed-dspark](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Maple-Preview | 2-bit MLX | AR | 1,329.7 | 56.4 |  2026-12-27 | unreleased | `45e1b83fb` | REVIEW | [maple](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 1,181.2 | 35.5 |  2026-12-27 | unreleased | `45e1b83fb` | REVIEW | [muse](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Muse Glimmer 1.5 30B | Native INT4 | AR | 974.6 | 31.2 |  2026-12-27 | unreleased | `45e1b83fb` | REVIEW | [int4](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | AR | 1,241.3 | 97.2 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [nemo](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | MTP | 1,209.1 | 135.7 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [nemo-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 2,091.8 | 91.7 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [ornith](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | 1,611.4 | 103.7 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [ornith-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.5-0.8B | GGUF Q4_1 | AR | 3,017.1 | 161.7 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [tiny_Q4_1](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.5-0.8B | GGUF Q4_K_M | AR | 3,236.3 | 207.4 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [tiny_Q4_K_M](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.5-0.8B | GGUF Q8_0 | AR | 9,080.7 | 219.6 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [tiny_Q8_0](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.5-0.8B | GGUF UD-Q4_K_XL | AR | 3,132.4 | 202.5 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [tiny_UD-Q4_K_XL](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 2,107.0 | 92.0 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [moe](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q3_K_M | AR | 1,420.8 | 88.7 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [ud_Q3_K_M](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 2,679.7 | 93.4 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [ud](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_S | AR | 2,882.5 | 92.9 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [ud_Q4_K_S](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 2,481.1 | 101.0 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [paro](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | MTP | 1,746.1 | 119.4 |  2026-12-27 | unreleased | `45e1b83fb` | REFRESH | [paro-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-a.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 794.8 | 29.6 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [dense](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | 746.1 | 55.0 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [dense-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | AR | 712.8 | 27.8 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [denseud](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | MTP | 662.4 | 44.1 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [denseud-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | AR | 728.2 | 26.0 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [denseud_Q4_K_S](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | MTP | 670.5 | 40.9 |  2026-12-27 | unreleased | `8232f3f04` | REVIEW | [denseud_Q4_K_S-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-b.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | AR | 3,426.9 | 110.8 |  2026-12-27 | unreleased | `af447f0fa` | REVIEW | [q4_UD-IQ3_XXS](results/2026-12-27-gfx1100-v0.13.0/rates-c.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | MTP | 3,184.0 | 143.5 |  2026-12-27 | unreleased | `af447f0fa` | REVIEW | [q4_UD-IQ3_XXS-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-c.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 4,147.4 | 103.0 |  2026-12-27 | unreleased | `af447f0fa` | REVIEW | [q4](results/2026-12-27-gfx1100-v0.13.0/rates-c.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | 3,761.5 | 143.4 |  2026-12-27 | unreleased | `af447f0fa` | REVIEW | [q4-mtp](results/2026-12-27-gfx1100-v0.13.0/rates-c.json) |

## gfx1100 · epyc · ROCm 7.15.0a20260711 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 3,803.3 | 55.2 |  2026-12-20 | unknown | `41b3f4467` | UNKNOWN | [gemma](results/2026-12-20-gfx1100-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 1,502.9 | 53.2 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [packed](results/2026-12-20-gfx1100-release/rates.json) |
| Maple-Preview | 2-bit MLX | AR | 1,374.7 | 57.2 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [maple](results/2026-12-20-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 1,125.3 | 35.5 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [muse](results/2026-12-20-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | Native INT4 | AR | 996.5 | 31.8 |  2026-12-20 | v0.10.0 | `34c3a1bfa` | REFRESH | [int4](results/2026-12-20-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 1,091.6 | 88.8 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [ornith](results/2026-12-20-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | 948.2 | 105.8 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [ornith-mtp](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_1 | AR | 2,967.2 | 152.1 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [tiny_Q4_1](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_K_M | AR | 3,005.5 | 195.9 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [tiny_Q4_K_M](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q8_0 | AR | 10,228.5 | 201.6 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [tiny_Q8_0](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF UD-Q4_K_XL | AR | 2,936.7 | 192.1 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [tiny_UD-Q4_K_XL](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 1,086.3 | 88.5 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [moe](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 2,004.7 | 90.0 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [ud](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 2,444.8 | 101.4 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [paro](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | MTP | 1,737.3 | 117.4 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [paro-mtp](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 528.6 | 29.1 |  2026-12-20 | v0.10.0 | `34c3a1bfa` | REFRESH | [dense](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | 511.1 | 51.2 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [dense-mtp](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | AR | 644.4 | 26.9 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [denseud](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | MTP | 608.8 | 44.0 |  2026-12-20 | v0.10.0 | `4f09d3ca4` | REFRESH | [denseud-mtp](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 2,831.9 | 98.2 |  2026-12-20 | unknown | `41b3f4467` | UNKNOWN | [q4](results/2026-12-20-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | 2,608.5 | 124.7 |  2026-12-20 | v0.10.0 | `34c3a1bfa` | REFRESH | [q4-mtp](results/2026-12-20-gfx1100-release/rates.json) |

## gfx1151 · gfx1151 · ROCm 10.2.0 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 1,895.8 | 43.0 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [gemma](results/2026-12-28-gfx1151-release/rates.json) |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | Assistant | — | 78.6 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [gemma](results/2026-12-28-gfx1151-mtp/rates.json) |
| Hy4 Flash | GGUF Q4_K_M | AR | 723.5 | 18.4 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [hy4](results/2026-12-28-gfx1151-release/rates.json) |
| Hy4.1 Flash | Native INT4 | AR | 856.1 | 19.0 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [hy41](results/2026-12-28-gfx1151-release/rates.json) |
| Hy4.1 Flash | Native INT4 | DFly | — | 37.6 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [hy41-dfly](results/2026-12-28-gfx1151-mtp/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 807.9 | 41.1 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [packed](results/2026-12-28-gfx1151-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | DSpark | — | 34.7 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [packed](results/2026-12-28-gfx1151-mtp/rates.json) |
| Laguna S 2.1 | GGUF Q4_K_M | AR | 659.9 | 23.2 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [laguna](results/2026-12-28-gfx1151-release/rates.json) |
| Maple-Preview | 2-bit MLX | AR | 753.4 | 51.2 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [maple](results/2026-12-28-gfx1151-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 611.8 | 14.0 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [muse](results/2026-12-28-gfx1151-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | DFlash2 | — | 37.0 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [muse](results/2026-12-28-gfx1151-mtp/rates.json) |
| NemoChonk Flash 422B-A24B | GGUF ternary (2.0 bpw) | AR | 446.1 | 16.1 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [nemo-flash](results/2026-12-28-gfx1151-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | AR | 1,452.1 | 52.7 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [nemo](results/2026-12-28-gfx1151-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 2,074.7 | 68.3 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [ornith](results/2026-12-28-gfx1151-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | — | 60.2 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [ornith](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 2,107.0 | 68.3 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [moe](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 1,889.8 | 60.8 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [ud](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 1,680.6 | 68.5 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [paro](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | UD-Q4_K_M | MTP | — | 66.8 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [ud](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.8 Flash-Next | GGUF UD-Q4_K_XL | AR | 1,043.5 | 19.0 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [flash](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.8 Flash-Next | GGUF UD-Q4_K_XL | MTP | — | 42.9 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [flash](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 603.5 | 12.2 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [dense](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | DFlash2 | — | 32.0 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [dense-dflash2](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | — | 29.4 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [dense](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 2,140.8 | 57.6 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [q4](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | — | 72.5 |  2026-12-28 | unreleased | `f38178a37` | UNCHANGED | [q4](results/2026-12-28-gfx1151-mtp/rates.json) |
