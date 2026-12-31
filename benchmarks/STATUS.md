# Benchmark status

Snapshot `3847ad04e` · [Scoreboard](README.md) · Live summary: `python3 scripts/bench_status.py`

Refresh means relevant code changed, not that throughput fell. Review shared changes before rerunning. Unknown means the measured commit was unavailable in the snapshot history. For live paths, run `python3 scripts/bench_status.py --model NAME --explain`.

Rates are median tokens/s. A dash means unmeasured. Speculative runs use provider-specific timing and are not paired speedups. Release is the first recorded tag containing the measured commit.

## gfx1100 · epyc · ROCm 10.2.0 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 3,837.8 | 71.3 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [gemma](results/2026-12-31-gfx1100-release/rates.json) |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | MTP | 3,791.8 | 129.3 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [gemma-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 1,509.9 | 53.5 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [packed](results/2026-12-31-gfx1100-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | DSpark | 1,391.0 | 46.5 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [packed-dspark](results/2026-12-31-gfx1100-release/rates.json) |
| Maple-Preview | 2-bit MLX | AR | 1,295.0 | 56.3 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [maple](results/2026-12-31-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 1,168.2 | 35.6 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [muse](results/2026-12-31-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | Native INT4 | AR | 973.4 | 31.2 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [int4](results/2026-12-31-gfx1100-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | AR | 1,235.2 | 96.6 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [nemo](results/2026-12-31-gfx1100-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | MTP | 1,211.6 | 140.4 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [nemo-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 2,067.4 | 91.1 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [ornith](results/2026-12-31-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | 1,638.7 | 72.9 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [ornith-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_1 | AR | 3,007.5 | 162.0 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [tiny_Q4_1](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_K_M | AR | 3,199.9 | 207.1 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [tiny_Q4_K_M](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q8_0 | AR | 8,968.5 | 218.6 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [tiny_Q8_0](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF UD-Q4_K_XL | AR | 3,120.0 | 202.9 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [tiny_UD-Q4_K_XL](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 2,079.7 | 91.2 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [moe](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q3_K_M | AR | 1,427.6 | 88.8 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [ud_Q3_K_M](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 2,684.9 | 93.3 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [ud](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_S | AR | 2,843.7 | 92.0 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [ud_Q4_K_S](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 2,449.2 | 100.9 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [paro](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | MTP | 1,772.9 | 119.4 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [paro-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 775.2 | 29.5 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [dense](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | 729.2 | 52.1 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [dense-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | AR | 708.1 | 27.8 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [denseud](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | MTP | 656.1 | 45.7 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [denseud-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | AR | 714.0 | 25.9 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [denseud_Q4_K_S](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | MTP | 665.3 | 41.1 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [denseud_Q4_K_S-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | AR | 3,432.6 | 123.5 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [q4_UD-IQ3_XXS](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | MTP | 2,751.5 | 143.4 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [q4_UD-IQ3_XXS-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 4,092.0 | 113.5 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [q4](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | 3,169.3 | 136.3 |  2026-12-31 | unreleased | `1cb4bd180` | UNCHANGED | [q4-mtp](results/2026-12-31-gfx1100-release/rates.json) |

## gfx1151 · gfx1151 · ROCm 10.2.0 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 1,895.8 | 43.0 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [gemma](results/2026-12-28-gfx1151-release/rates.json) |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | Assistant | — | 78.6 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [gemma](results/2026-12-28-gfx1151-mtp/rates.json) |
| Hy4 Flash | GGUF Q4_K_M | AR | 723.5 | 18.4 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [hy4](results/2026-12-28-gfx1151-release/rates.json) |
| Hy4.1 Flash | Native INT4 | AR | 856.1 | 19.0 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [hy41](results/2026-12-28-gfx1151-release/rates.json) |
| Hy4.1 Flash | Native INT4 | DFly | — | 37.6 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [hy41-dfly](results/2026-12-28-gfx1151-mtp/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 807.9 | 41.1 |  2026-12-28 | unreleased | `f38178a37` | REVIEW | [packed](results/2026-12-28-gfx1151-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | DSpark | — | 34.7 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [packed](results/2026-12-28-gfx1151-mtp/rates.json) |
| Laguna S 2.1 | GGUF Q4_K_M | AR | 659.9 | 23.2 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [laguna](results/2026-12-28-gfx1151-release/rates.json) |
| Maple-Preview | 2-bit MLX | AR | 753.4 | 51.2 |  2026-12-28 | unreleased | `f38178a37` | REVIEW | [maple](results/2026-12-28-gfx1151-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 611.8 | 14.0 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [muse](results/2026-12-28-gfx1151-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | DFlash2 | — | 37.0 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [muse](results/2026-12-28-gfx1151-mtp/rates.json) |
| NemoChonk Flash 422B-A24B | GGUF ternary (2.0 bpw) | AR | 446.1 | 16.1 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [nemo-flash](results/2026-12-28-gfx1151-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | AR | 1,452.1 | 52.7 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [nemo](results/2026-12-28-gfx1151-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 2,074.7 | 68.3 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [ornith](results/2026-12-28-gfx1151-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | — | 60.2 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [ornith](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 2,107.0 | 68.3 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [moe](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 1,889.8 | 60.8 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [ud](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 1,680.6 | 68.5 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [paro](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | UD-Q4_K_M | MTP | — | 66.8 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [ud](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.8 Flash-Next | GGUF UD-Q4_K_XL | AR | 1,043.5 | 19.0 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [flash](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.8 Flash-Next | GGUF UD-Q4_K_XL | MTP | — | 42.9 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [flash](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 603.5 | 12.2 |  2026-12-28 | unreleased | `f38178a37` | REVIEW | [dense](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | DFlash2 | — | 32.0 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [dense-dflash2](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | — | 29.4 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [dense](results/2026-12-28-gfx1151-mtp/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 2,140.8 | 57.6 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [q4](results/2026-12-28-gfx1151-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | — | 72.5 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [q4](results/2026-12-28-gfx1151-mtp/rates.json) |
