# Strix Halo prefill length sweep, 2026-12-31

[Timings and commands](2026-12-31-gfx1151-prefill-lengths.json) · [Benchmark report](../README.md)

Radeon 8060S (`gfx1151`), Ryzen AI Max+ 395, Linux 7.3.8-1-cachyos, TheRock 10.2 Python 3.12.13, ROCm 10.2.0, clean `499e72122`; Gemma 4 with drafts at `1cd290564`, which only changes how it checks them, with `hrx-loom` 0.3.0. One request, one output token, prefix cache off, medians over code, English, Japanese and mixed Japanese/English, three measurements each after a warmup. The script is [`scripts/bench_prefill_lengths.py`](../../scripts/bench_prefill_lengths.py).

| Model | Quant | 512 | 1,024 | 4,096 |
| --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | 1,873.3 | 2,049.6 | 1,928.5 |
| Hy4 Flash | GGUF `Q4_K_M` | 692.6 | 708.4 | 710.2 |
| Hy4.1 Flash | Native INT4 | 836.3 | 1,024.4 | 1,144.0 |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | 788.3 | 881.2 | 858.2 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | 615.0 | 642.5 | 620.5 |
| NemoChonk Flash 422B-A24B | GGUF ternary (2.0 bpw) | 438.7 | 522.9 | 630.3 |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | 1,456.1 | 1,933.2 | 2,457.0 |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | 2,073.1 | 2,427.7 | 2,482.9 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | 2,104.2 | 2,446.3 | 2,486.1 |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | 1,907.8 | 2,478.9 | 2,481.5 |
| Qwen3.6-35B-A3B | ParoQuant W4 | 1,686.0 | 1,814.3 | 1,795.3 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | 1,082.2 | 1,341.7 | 1,763.4 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | 591.2 | 589.8 | 569.4 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | 2,404.0 | 2,833.9 | 2,986.6 |

Tokens per second. At 16,384 tokens Hy4.1 Flash reads 1,129.9 and Hy4 Flash 702.5. Against [v0.13.0](2026-12-28-gfx1151-prefill-lengths.md), Qwen4-35B-A3B gains +11.8% at 512 and +12.0% at 1,024 tokens, and Qwen3.8 Flash-Next +8.2% at 4,096. All others stay within 1.4%.
