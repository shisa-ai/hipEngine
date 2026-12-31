# Strix Halo decode rates with drafts, 2026-12-31

[Timings, commands and draft counts](rates.json) · [Environment](environment.json) · [Without drafts](../2026-12-31-gfx1151-release/README.md)

Radeon 8060S (`gfx1151`), Ryzen AI Max+ 395, Linux 7.3.8-1-cachyos, TheRock 10.2 Python 3.12.13, ROCm 10.2.0, clean `499e72122`; Gemma 4 with drafts at `1cd290564`, which only changes how it checks them, with `hrx-loom` 0.3.0. The workload is that of the [plain runs](../2026-12-31-gfx1151-release/README.md): 512 inputs, 129 greedy outputs, medians of 12 calls over four categories.

| Model | Quant | Mode | Decode: v0.13.0 → now | Accepted | Peak GiB |
| --- | --- | --- | ---: | ---: | ---: |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | MTP (NextN) | 60.2 → 64.6 (+7.3%) | 75.7% | 24.26 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | MTP (Q8 head) | 72.5 → 78.9 (+8.8%) | 69.0% | 30.35 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | DFlash2 | 37.0 → 35.5 (-4.1%) | 65.2% | 18.91 |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | DSpark | 34.7 → 39.6 (+14.0%) | 99.6% | 17.25 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | MTP (NextN) | 29.4 → 29.5 (+0.2%) | 63.2% | 26.40 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | DFlash2 | 32.0 → 36.2 (+13.1%) | 57.7% | 33.59 |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | Assistant (Q8) | 78.6 → 89.5 (+13.9%) | 75.9% | 33.73 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | MTP (Q8 head) | 42.9 → 43.9 (+2.5%) | 67.1% | 87.98 |
| Qwen3.6-35B-A3B | UD-Q4_K_M | MTP (NextN) | 66.8 → 70.7 (+5.9%) | 72.5% | 25.06 |
| Hy4.1 Flash | Native INT4 | DFly | 37.6 → 37.5 (-0.3%) | 73.8% | 90.71 |

The [v0.13.0 rates](../2026-12-28-gfx1151-mtp/README.md) come from the same machine and workload. These are separate runs, not paired speedups.

- **Qwen4-35B-A3B** is measured with its MTP head, for comparison with v0.13.0. By default it drafts with DFlash2 now, see [Qwen4 under load](../2026-12-31-gfx1151-qwen4-load/README.md).
- **Gemma 4** checks drafts on the kernels for prompts in the production profile. Its text differs from that of v0.13.0, and so does the share of accepted drafts.
- **Muse Glimmer** accepts fewer drafts of slightly different text. Its cycles take as long as before.

**NemoChonk Nano 95B-A7B** runs the [24-token bench](nemochonk-bench.json), which times the whole request after loading:

| Workload | v0.13.0 | Now |
| --- | ---: | ---: |
| Prefill, 512 tokens | 1,805.0 | 1,816.4 |
| Prefill, 4,096 tokens | 2,576.5 | 2,576.6 |
| Prefill, 16,384 tokens | 2,659.7 | 2,666.5 |
| Plain decode | 51.8 | 51.7 |
| MTP, depth 2 | 71.2 | 68.7 |
| MTP, adaptive depth | 70.7 | 68.2 |

## Reproduce

The `command` arrays in `rates.json` give the script and arguments for each model.
