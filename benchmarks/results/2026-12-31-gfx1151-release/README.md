# Strix Halo release measurements of 2026-12-31

[Results, commands and output hashes](rates.json) · [Environment](environment.json) · [With drafts](../2026-12-31-gfx1151-mtp/README.md) · [Prompt lengths](../2026-12-31-gfx1151-prefill-lengths.md) · [Qwen4 under load](../2026-12-31-gfx1151-qwen4-load/README.md)

Radeon 8060S (`gfx1151`), Ryzen AI Max+ 395, Linux 7.3.8-1-cachyos, TheRock 10.2 Python 3.12.13, ROCm 10.2.0, clean `499e72122`; Gemma 4 with drafts at `1cd290564`, which only changes how it checks them. The Loom compiler (`hrx-loom` 0.3.0) was installed, as `pip install hipengine` does.

One request, 4,096 context, prefix cache off, 512 inputs and 129 greedy outputs, which leaves 128 decode steps. Medians of 12 calls: three measured after one warmup for each of code, English, Japanese and mixed Japanese/English.

| Model | Quant | Prefill: v0.13.0 → now | Decode: v0.13.0 → now | Peak GiB |
| --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | 1,895.8 → 1,898.1 (+0.1%) | 43.0 → 42.9 (-0.1%) | 32.32 |
| Hy4 Flash | GGUF `Q4_K_M` | 723.5 → 701.8 (-3.0%) | 18.4 → 18.4 (-0.1%) | 94.11 |
| Hy4.1 Flash | Native INT4 | 856.1 → 858.0 (+0.2%) | 19.0 → 19.0 (+0.0%) | 90.86 |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | 807.9 → 809.8 (+0.2%) | 41.1 → 41.1 (+0.0%) | 16.78 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | 611.8 → 616.3 (+0.7%) | 14.0 → 14.0 (+0.0%) | 16.87 |
| NemoChonk Flash 422B-A24B | GGUF ternary (2.0 bpw) | 446.1 → 445.3 (-0.2%) | 16.1 → 16.1 (-0.1%) | 108.90 |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | 1,452.1 → 1,450.9 (-0.1%) | 52.7 → 52.7 (-0.0%) | 54.77 |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | 2,074.7 → 2,062.6 (-0.6%) | 68.3 → 68.4 (+0.1%) | 22.20 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | 2,107.0 → 2,106.2 (-0.0%) | 68.3 → 68.4 (+0.0%) | 22.21 |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | 1,889.8 → 1,901.7 (+0.6%) | 60.8 → 60.9 (+0.1%) | 22.99 |
| Qwen3.6-35B-A3B | ParoQuant W4 | 1,680.6 → 1,682.2 (+0.1%) | 68.5 → 68.6 (+0.2%) | 35.06 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | 1,043.5 → 1,101.9 (+5.6%) | 19.0 → 21.9 (+15.4%) | 83.69 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | 603.5 → 602.5 (-0.2%) | 12.2 → 12.2 (+0.0%) | 24.21 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | 2,140.8 → 2,407.1 (+12.4%) | 57.6 → 65.0 (+12.9%) | 28.31 |

The [v0.13.0 rates](../2026-12-28-gfx1151-release/README.md) come from the same machine and workload. These are separate runs, not paired speedups.

- **Qwen4-35B-A3B** and **Qwen3.8 Flash-Next** read short prompts and decode faster.
- **Laguna S 2.1** and **Maple** were not measured this time. Their [v0.13.0 rates](../2026-12-28-gfx1151-release/README.md) stand.

Peak is sampled VRAM plus GTT use of the device, plus the process's anonymous memory. It is not a minimum requirement.

## Quality of the changed kernels

The [quality gate](../../../docs/EXECUTION-PROFILES.md) compares the `production` profile with `strict` on 52 texts. Lower is better; a negative difference favours `production`.

| Model | Difference in loss, nats per token | Gold tokens | Result |
| --- | ---: | ---: | --- |
| [Qwen4-35B-A3B](../2026-12-31-gfx1151-qwen4-35b-quality-52-texts.json) | -0.0004 ± 0.0046 | 10,427 | passed |
| [Qwen3.8 Flash-Next](../2026-12-31-gfx1151-flash-next-quality-52-texts.json) | -0.0010 ± 0.0012 | 10,427 | passed |

Neither difference is more than rounding, in any category. Both profiles answer all 16 questions about long texts correctly on both models.

## Checks

Outputs repeated within each prompt for every model. A separate check found finite logits for nine of the models. Its script does not run with NemoChonk Nano.

## Reproduce

Use a clean checkout and `scripts/run_gfx1151_bench.sh`. The `command` arrays in `rates.json` give the script and arguments for each model.
