# Strix Halo decode rates with drafts for v0.13.0

[Timings, commands and draft counts](rates.json) · [Environment](environment.json) · [Without drafts](../2026-12-28-gfx1151-release/README.md)

Radeon 8060S (`gfx1151`), Ryzen AI Max+ 395, Linux 7.3.8-1-cachyos, TheRock 10.2 Python 3.12.13, ROCm 10.2.0, `accelerator-performance` profile, clean `f38178a37`, with `hrx-loom` 0.3.0. The workload is that of the [plain runs](../2026-12-28-gfx1151-release/README.md): 512 inputs, 129 greedy outputs, medians of 12 calls over four categories.

| Model | Quant | Mode | Decode: before → now | Accepted | Peak GiB |
| --- | --- | --- | ---: | ---: | ---: |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | MTP (NextN) | 60.5 → 60.2 (-0.6%) | 73.0% | 28.13 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | MTP (Q8 head) | 64.1 → 72.5 (+13.1%) | 48.9% | 30.41 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | DFlash2 | 36.8 → 37.0 (+0.5%) | 66.2% | 19.02 |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | DSpark | 34.8 → 34.7 (-0.1%) | 96.9% | 17.24 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | MTP (NextN) | 29.4 → 29.4 (+0.1%) | 63.9% | 26.41 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | DFlash2 | 32.4 → 32.0 (-1.1%) | 55.2% | 35.71 |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | Assistant (Q8) | 78.9 → 78.6 (-0.4%) | 71.5% | 33.68 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | MTP (Q8 head) | 43.3 → 42.9 (-1.0%) | 67.3% | 87.68 |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | MTP (NextN) | 67.2 → 66.8 (-0.6%) | 71.4% | 28.60 |
| Hy4.1 Flash | Native INT4 | DFly | 37.7 → 37.6 (-0.3%) | 73.8% | 90.71 |

"Before" is the rate in the README or the benchmark report. These are separate runs, not paired speedups. Qwen4-35B-A3B gains from cheaper checks of its drafts and from Loom. The categories differ in how often drafts are accepted, so their rates differ too; `rates.json` has them all.

## Other workloads

**Qwen3.6-35B-A3B ParoQuant W4** streams the [18 prompts of the last run](../2026-12-20-gfx1151-paro-mtp/README.md), 128 outputs each, with two candidates ([data](paro-streaming.json)):

| Prompts | Plain decode | MTP decode | Plain whole call | MTP whole call |
| --- | ---: | ---: | ---: | ---: |
| All | 67.79 | 71.68 | 64.93 | 67.19 |
| Category suite | 67.73 | 70.15 | 64.91 | 65.91 |
| Heldouts | 67.87 | 73.68 | 64.96 | 68.85 |

MTP decode was 70.68 tok/s in the last run. The median time to the first token is 96 ms plain and 132 ms with MTP. Plain and MTP texts match on 10 of 18 prompts. The three prompts of repeated tokens were not run again.

**NemoChonk Nano 95B-A7B** runs the [24-token bench](nemochonk-bench.json), which times the whole request after loading:

| Workload | Before | Now |
| --- | ---: | ---: |
| Prefill, 512 tokens | 1,776.7 | 1,805.0 |
| Prefill, 4,096 tokens | 2,553.6 | 2,576.5 |
| Prefill, 16,384 tokens | 2,638.2 | 2,659.7 |
| Plain decode | 47.3 | 51.8 |
| MTP, depth 2 | 63.4 | 71.2 |
| MTP, adaptive depth | 63.2 | 70.7 |

All MTP runs give the same tokens as plain decoding.

## Reproduce

The `command` arrays in `rates.json` give the script and arguments for each model. The scripts are in the [2026-12-22](../2026-12-22-gfx1151-mtp/README.md) and [2026-12-24](../2026-12-24-gfx1151-mtp/README.md) results. ParoQuant uses [`mtp_matrix.py`](../2026-12-20-gfx1151-paro-mtp/mtp_matrix.py).
