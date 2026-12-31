# Benchmark status

Snapshot `70976f0f3` · [Scoreboard](README.md) · Live summary: `python3 scripts/bench_status.py`

Refresh means relevant code changed, not that throughput fell. Review shared changes before rerunning. Unknown means the measured commit was unavailable in the snapshot history. For live paths, run `python3 scripts/bench_status.py --model NAME --explain`.

Rates are median tokens/s. A dash means unmeasured. Speculative runs use provider-specific timing and are not paired speedups. Release is the first recorded tag containing the measured commit.

## gfx1100 · epyc · ROCm 10.2.0 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 3,837.8 | 71.3 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [gemma](results/2026-12-31-gfx1100-release/rates.json) |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | MTP | 3,791.8 | 129.3 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [gemma-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 1,509.9 | 53.5 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [packed](results/2026-12-31-gfx1100-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | DSpark | 1,391.0 | 46.5 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [packed-dspark](results/2026-12-31-gfx1100-release/rates.json) |
| Maple-Preview | 2-bit MLX | AR | 1,295.0 | 56.3 |  2026-12-31 | unreleased | `1cb4bd180` | REVIEW | [maple](results/2026-12-31-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 1,168.2 | 35.6 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [muse](results/2026-12-31-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | Native INT4 | AR | 973.4 | 31.2 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [int4](results/2026-12-31-gfx1100-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | AR | 1,235.2 | 96.6 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [nemo](results/2026-12-31-gfx1100-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | MTP | 1,211.6 | 140.4 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [nemo-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 2,067.4 | 91.1 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [ornith](results/2026-12-31-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | 1,638.7 | 72.9 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [ornith-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_1 | AR | 3,007.5 | 162.0 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [tiny_Q4_1](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_K_M | AR | 3,199.9 | 207.1 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [tiny_Q4_K_M](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q8_0 | AR | 8,968.5 | 218.6 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [tiny_Q8_0](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF UD-Q4_K_XL | AR | 3,120.0 | 202.9 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [tiny_UD-Q4_K_XL](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 2,079.7 | 91.2 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [moe](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q3_K_M | AR | 1,427.6 | 88.8 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [ud_Q3_K_M](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 2,684.9 | 93.3 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [ud](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_S | AR | 2,843.7 | 92.0 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [ud_Q4_K_S](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 2,449.2 | 100.9 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [paro](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | MTP | 1,772.9 | 119.4 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [paro-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 775.2 | 29.5 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [dense](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | 729.2 | 52.1 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [dense-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | AR | 708.1 | 27.8 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [denseud](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | MTP | 656.1 | 45.7 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [denseud-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | AR | 714.0 | 25.9 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [denseud_Q4_K_S](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | MTP | 665.3 | 41.1 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [denseud_Q4_K_S-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | AR | 3,432.6 | 123.5 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [q4_UD-IQ3_XXS](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | MTP | 2,751.5 | 143.4 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [q4_UD-IQ3_XXS-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 4,092.0 | 113.5 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [q4](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | 3,169.3 | 136.3 |  2026-12-31 | unreleased | `1cb4bd180` | REFRESH | [q4-mtp](results/2026-12-31-gfx1100-release/rates.json) |

## gfx1151 · gfx1151 · ROCm 10.2.0 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 1,898.1 | 42.9 |  2026-12-31 | unreleased | `499e72122` | REFRESH | [gemma](results/2026-12-31-gfx1151-release/rates.json) |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | Assistant | — | 89.5 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [gemma](results/2026-12-31-gfx1151-mtp/rates.json) |
| Hy4 Flash | GGUF Q4_K_M | AR | 701.8 | 18.4 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [hy4](results/2026-12-31-gfx1151-release/rates.json) |
| Hy4.1 Flash | Native INT4 | AR | 858.0 | 19.0 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [hy41](results/2026-12-31-gfx1151-release/rates.json) |
| Hy4.1 Flash | Native INT4 | DFly | — | 37.5 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [hy41-dfly](results/2026-12-31-gfx1151-mtp/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 809.8 | 41.1 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [packed](results/2026-12-31-gfx1151-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | DSpark | — | 39.6 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [packed](results/2026-12-31-gfx1151-mtp/rates.json) |
| Laguna S 2.1 | GGUF Q4_K_M | AR | 659.9 | 23.2 |  2026-12-28 | unreleased | `f38178a37` | REFRESH | [laguna](results/2026-12-28-gfx1151-release/rates.json) |
| Maple-Preview | 2-bit MLX | AR | 753.4 | 51.2 |  2026-12-28 | unreleased | `f38178a37` | REVIEW | [maple](results/2026-12-28-gfx1151-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 616.3 | 14.0 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [muse](results/2026-12-31-gfx1151-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | DFlash2 | — | 35.5 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [muse](results/2026-12-31-gfx1151-mtp/rates.json) |
| NemoChonk Flash 422B-A24B | GGUF ternary (2.0 bpw) | AR | 445.3 | 16.1 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [nemo-flash](results/2026-12-31-gfx1151-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | AR | 1,450.9 | 52.7 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [nemo](results/2026-12-31-gfx1151-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 2,062.6 | 68.4 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [ornith](results/2026-12-31-gfx1151-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | — | 64.6 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [ornith](results/2026-12-31-gfx1151-mtp/rates.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 2,106.2 | 68.4 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [moe](results/2026-12-31-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 1,901.7 | 60.9 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [ud](results/2026-12-31-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 1,682.2 | 68.6 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [paro](results/2026-12-31-gfx1151-release/rates.json) |
| Qwen3.6-35B-A3B | UD-Q4_K_M | MTP | — | 70.7 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [ud](results/2026-12-31-gfx1151-mtp/rates.json) |
| Qwen3.8 Flash-Next | GGUF UD-Q4_K_XL | AR | 1,101.9 | 21.9 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [flash](results/2026-12-31-gfx1151-release/rates.json) |
| Qwen3.8 Flash-Next | GGUF UD-Q4_K_XL | MTP | — | 43.9 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [flash](results/2026-12-31-gfx1151-mtp/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 602.5 | 12.2 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [dense](results/2026-12-31-gfx1151-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | DFlash2 | — | 36.2 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [dense-dflash2](results/2026-12-31-gfx1151-mtp/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | — | 29.5 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [dense](results/2026-12-31-gfx1151-mtp/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 2,407.1 | 65.0 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [q4](results/2026-12-31-gfx1151-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | — | 78.9 |  2026-12-31 | unreleased | `499e72122` | UNCHANGED | [q4](results/2026-12-31-gfx1151-mtp/rates.json) |
