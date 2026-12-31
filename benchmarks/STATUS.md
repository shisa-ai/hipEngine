# Benchmark status

Snapshot `11c2f0d93` · [Scoreboard](README.md) · Live summary: `python3 scripts/bench_status.py`

Refresh means relevant code changed, not that throughput fell. Review shared changes before rerunning. Unknown means the measured commit was unavailable in the snapshot history. For live paths, run `python3 scripts/bench_status.py --model NAME --explain`.

Rates are median tokens/s. A dash means unmeasured. Speculative runs use provider-specific timing and are not paired speedups. Release is the first recorded tag containing the measured commit.

## gfx1100 · epyc · ROCm 10.2.0 · 512 input / 129 output

| Model | Quant | Mode | Prefill | Decode | Tested | Release | Commit | Status | Evidence |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | AR | 3,830.7 | 71.4 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [gemma](results/2026-12-31-gfx1100-release/rates.json) |
| Gemma 4 26B-A4B | GGUF UD-Q4_K_XL | MTP | 3,893.5 | 158.6 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [gemma-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | AR | 1,506.8 | 53.6 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [packed](results/2026-12-31-gfx1100-release/rates.json) |
| Inkling 2 Mini | GGUF UD-Q4_K_M | DSpark | 1,395.6 | 50.8 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [packed-dspark](results/2026-12-31-gfx1100-release/rates.json) |
| Maple-Preview | 2-bit MLX | AR | 1,302.0 | 56.3 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [maple](results/2026-12-31-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | GGUF UD-Q4_K_XL | AR | 1,158.7 | 35.5 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [muse](results/2026-12-31-gfx1100-release/rates.json) |
| Muse Glimmer 1.5 30B | Native INT4 | AR | 971.3 | 31.2 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [int4](results/2026-12-31-gfx1100-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | AR | 1,234.3 | 96.5 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [nemo](results/2026-12-31-gfx1100-release/rates.json) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | MTP | 1,210.1 | 140.6 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [nemo-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | AR | 2,058.5 | 91.0 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [ornith](results/2026-12-31-gfx1100-release/rates.json) |
| Ornith 1.5 35B-A3B | GGUF Q4_K_M | MTP | 1,620.5 | 72.9 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [ornith-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_1 | AR | 2,988.7 | 161.7 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [tiny_Q4_1](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q4_K_M | AR | 3,195.2 | 207.0 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [tiny_Q4_K_M](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF Q8_0 | AR | 9,031.4 | 218.2 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [tiny_Q8_0](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.5-0.8B | GGUF UD-Q4_K_XL | AR | 3,109.6 | 202.8 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [tiny_UD-Q4_K_XL](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF Q4_K_M | AR | 2,076.0 | 91.1 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [moe](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q3_K_M | AR | 1,421.3 | 88.9 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [ud_Q3_K_M](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_M | AR | 2,679.7 | 93.3 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [ud](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | GGUF UD-Q4_K_S | AR | 2,836.5 | 92.0 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [ud_Q4_K_S](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | AR | 2,455.5 | 106.2 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [paro](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.6-35B-A3B | ParoQuant W4 | MTP | 1,790.4 | 120.5 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [paro-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | AR | 774.1 | 29.5 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [dense](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF Q4_K_M | MTP | 735.4 | 53.7 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [dense-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | AR | 706.3 | 27.7 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [denseud](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_M | MTP | 656.1 | 46.0 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [denseud-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | AR | 712.5 | 25.8 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [denseud_Q4_K_S](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen3.8-27B Dense | GGUF UD-Q4_K_S | MTP | 668.0 | 41.5 |  2026-12-31 | unreleased | `1cd290564` | UNCHANGED | [denseud_Q4_K_S-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | AR | 3,426.8 | 123.3 |  2026-12-31 | unreleased | `1cd290564` | REFRESH | [q4_UD-IQ3_XXS](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-IQ3_XXS | MTP | 2,752.3 | 132.1 |  2026-12-31 | unreleased | `1cd290564` | REFRESH | [q4_UD-IQ3_XXS-mtp](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 4,118.0 | 113.4 |  2026-12-31 | unreleased | `1cd290564` | REFRESH | [q4](results/2026-12-31-gfx1100-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | 3,208.0 | 138.2 |  2026-12-31 | unreleased | `1cd290564` | REFRESH | [q4-mtp](results/2026-12-31-gfx1100-release/rates.json) |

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
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | AR | 2,407.1 | 65.0 |  2026-12-31 | unreleased | `499e72122` | REFRESH | [q4](results/2026-12-31-gfx1151-release/rates.json) |
| Qwen4-35B-A3B | GGUF UD-Q4_K_XL | MTP | — | 78.9 |  2026-12-31 | unreleased | `499e72122` | REFRESH | [q4](results/2026-12-31-gfx1151-mtp/rates.json) |
