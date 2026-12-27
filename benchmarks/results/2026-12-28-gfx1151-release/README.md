# Strix Halo release measurements for v0.13.0

[Results, commands and output hashes](rates.json) · [Environment](environment.json) · [With drafts](../2026-12-28-gfx1151-mtp/README.md) · [Prompt lengths](../2026-12-28-gfx1151-prefill-lengths.md)

Radeon 8060S (`gfx1151`), Ryzen AI Max+ 395, Linux 7.3.8-1-cachyos, TheRock 10.2 Python 3.12.13, ROCm 10.2.0, `accelerator-performance` profile, clean `f38178a37`. The Loom compiler (`hrx-loom` 0.3.0) was installed, as `pip install hipengine` now does.

One request, 4,096 context, prefix cache off, 512 inputs and 129 greedy outputs, which leaves 128 decode steps. Medians of 12 calls: three measured after one warmup for each of code, English, Japanese and mixed Japanese/English.

| Model | Quant | Prefill: before → now | Decode: before → now | Peak GiB |
| --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | 1,896.4 → 1,895.8 (-0.0%) | 43.0 → 43.0 (-0.1%) | 32.33 |
| Hy4 Flash | GGUF `Q4_K_M` | 727.6 → 723.5 (-0.6%) | 18.4 → 18.4 (-0.1%) | 94.15 |
| Hy4.1 Flash | Native INT4 | 859.5 → 856.1 (-0.4%) | 19.0 → 19.0 (+0.2%) | 90.76 |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | 809.9 → 807.9 (-0.2%) | 41.1 → 41.1 (-0.1%) | 16.78 |
| Laguna S 2.1 | GGUF `Q4_K_M` | 654.2 → 659.9 (+0.9%) | 23.2 → 23.2 (+0.1%) | 74.51 |
| Maple-Preview | 2-bit MLX | 754.5 → 753.4 (-0.1%) | 51.2 | 5.70 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | 611.7 → 611.8 (+0.0%) | 14.0 → 14.0 (-0.0%) | 16.87 |
| NemoChonk Flash 422B-A24B | GGUF ternary (2.0 bpw) | 443.7 → 446.1 (+0.5%) | 15.3 → 16.1 (+5.2%) | 102.46 |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | 1,428.8 → 1,452.1 (+1.6%) | 44.7 → 52.7 (+17.8%) | 54.99 |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | 2,071.6 → 2,074.7 (+0.1%) | 68.5 → 68.3 (-0.4%) | 22.20 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | 2,109.7 → 2,107.0 (-0.1%) | 68.4 → 68.3 (-0.2%) | 22.21 |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | 1,904.6 → 1,889.8 (-0.8%) | 60.7 → 60.8 (+0.2%) | 22.99 |
| Qwen3.6-35B-A3B | ParoQuant W4 | 1,680.3 → 1,680.6 (+0.0%) | 68.7 → 68.5 (-0.4%) | 35.15 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | 1,039.3 → 1,043.5 (+0.4%) | 18.9 → 19.0 (+0.6%) | 83.67 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | 603.4 → 603.5 (+0.0%) | 12.1 → 12.2 (+0.2%) | 24.21 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | 2,084.4 → 2,140.8 (+2.7%) | 56.9 → 57.6 (+1.2%) | 28.35 |

"Before" is the rate the README showed for v0.12.1, or the last one in the benchmark report. These are separate runs, not paired speedups.

- **NemoChonk Nano** decodes 18% faster.
- **Maple** has no "before" for decode. The README showed 153.2 tok/s, measured after short prompts. After 512 tokens it is 51.2. After short prompts it is still 153.8.
- **Laguna** ran from the older upload at revision `e08e1fe855`. hipEngine cannot load the file that replaced it.

Peak is sampled VRAM plus GTT use of the device, plus the process's anonymous memory. It is not a minimum requirement.

## Qwen4-35B-A3B with and without Loom

Both arms ran back to back at the same commit ([data](../2026-12-28-gfx1151-qwen4-loom.json)). Qwen3.8 Flash-Next was the control. It has no Loom kernels.

| Workload | Without Loom | With Loom | Change |
| --- | ---: | ---: | ---: |
| Prefill, 512 tokens | 2,093.4 | 2,150.3 | +2.7% |
| Prefill, 1,024 tokens | 2,381.9 | 2,531.2 | +6.3% |
| Prefill, 4,096 tokens | 2,857.9 | 3,007.4 | +5.2% |
| Decode | 57.6 | 57.6 | +0.1% |
| Decode with MTP | 71.0 | 72.5 | +2.1% |

The [quality gate](../2026-12-28-gfx1151-qwen4-35b-loom-quality-52-texts.json) passes with Loom, at 0.0013 ± 0.0039 nats/token worse than `strict` over 52 texts. Most of those prompts are too short to use the Loom kernels. The [gate with 48 long prompts](../2026-12-28-gfx1151-qwen4-35b-loom-quality-long-history.json) uses them and passes at 0.0001 ± 0.0037 better than `strict`.

## Checks

Outputs repeated within each prompt for every model. A separate check found finite logits for nine of the models. Its script no longer runs with NemoChonk Nano.

## Reproduce

Use a clean checkout and `scripts/run_gfx1151_bench.sh`. The `command` arrays in `rates.json` give the script and arguments for each model. The scripts are in the [2026-12-22 release](../2026-12-22-gfx1151-release/README.md#reproduce), and `scripts/bench_prefill_lengths.py` for the models added since.
