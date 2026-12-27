# Strix Halo prefill length sweep for v0.13.0

[Timings and commands](2026-12-28-gfx1151-prefill-lengths.json) · [Benchmark report](../README.md)

Radeon 8060S (`gfx1151`), Ryzen AI Max+ 395, Linux 7.3.8-1-cachyos, TheRock 10.2 Python 3.12.13, ROCm 10.2.0, `accelerator-performance` profile, clean `f38178a37`, with `hrx-loom` 0.3.0. One request, one output token, prefix cache off, medians over code, English, Japanese and mixed Japanese/English, three measurements each after a warmup. Maple has one measurement per category. The script is [`scripts/bench_prefill_lengths.py`](../../scripts/bench_prefill_lengths.py).

| Model | Quant | 512 | 1,024 | 4,096 |
| --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | 1,874.8 | 2,049.1 | 1,937.6 |
| Hy4 Flash | GGUF `Q4_K_M` | 693.4 | 708.3 | 713.2 |
| Hy4.1 Flash | Native INT4 | 834.3 | 1,026.7 | 1,145.7 |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | 787.3 | 881.5 | 860.6 |
| Laguna S 2.1 | GGUF `Q4_K_M` | 645.5 | 665.3 | 558.1 |
| Maple-Preview | 2-bit MLX | 753.7 | 101.8 | 61.6 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | 612.2 | 639.4 | 617.9 |
| NemoChonk Flash 422B-A24B | GGUF ternary (2.0 bpw) | 439.7 | 522.8 | 627.6 |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | 1,453.9 | 1,932.3 | 2,450.3 |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | 2,082.9 | 2,461.2 | 2,495.1 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | 2,118.1 | 2,470.1 | 2,502.3 |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | 1,907.0 | 2,502.2 | 2,480.7 |
| Qwen3.6-35B-A3B | ParoQuant W4 | 1,682.6 | 1,816.4 | 1,801.1 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | 1,040.0 | 1,256.1 | 1,630.0 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | 591.6 | 590.7 | 570.2 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | 2,150.3 | 2,531.2 | 3,007.4 |

Tokens per second. At 16,384 tokens Hy4.1 Flash reads 1,131.9 and Hy4 Flash 705.5.

Laguna and Maple ran at `f53b214d0`, which changes only the timing script. They read long prompts in pieces, and the timer used to stop after the first.
