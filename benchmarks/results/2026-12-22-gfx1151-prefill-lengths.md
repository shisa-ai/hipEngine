# Strix Halo prefill length sweep

[Raw timings and provenance](2026-12-22-gfx1151-prefill-lengths.json) · [Inkling 2 Mini timings](2026-12-23-gfx1151-inkling2-prefill-lengths.json) · [Benchmark report](../README.md)

Single-request prefill tok/s on Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`)
at 512, 1,024 and 4,096 prompt tokens. Medians over the four canonical
categories (`code`, `general_en`, `general_ja`, `mixed_ja_en`), one warmup and
three measurements per category, one output token, 8,192 context, prefix cache
off, with the same per-model timing boundaries as the
[2026-12-22 release](../2026-12-22-gfx1151-release/README.md). The sweep script
is [`scripts/bench_prefill_lengths.py`](../../scripts/bench_prefill_lengths.py).

| Model | Quant | 512 tok/s | 1,024 tok/s | 4,096 tok/s |
| --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | 1868.9 | 2051.6 | 1923.3 |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | 788.4 | 880.8 | 861.9 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | 610.2 | 638.0 | 616.5 |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | 1432.2 | 1920.4 | 2441.1 |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | 2074.3 | 2444.6 | 2498.5 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | 2114.1 | 2475.6 | 2500.3 |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | 1904.6 | 2497.7 | 2472.4 |
| Qwen3.6-35B-A3B | ParoQuant W4 | 1681.7 | 1813.2 | 1793.2 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | 1039.2 | 1251.4 | 1628.2 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | 592.3 | 591.4 | 570.7 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | 2084.9 | 2371.4 | 2852.3 |

Inkling 2 Mini was measured separately on 2026-12-23 at `d7019c56e`; raw
timings are in the [Inkling prefill artifact](2026-12-23-gfx1151-inkling2-prefill-lengths.json).
The script accepts additional lengths; for 8,192-token prompts use
`--lengths 512,1024,4096,8192 --max-sequence-length 8193`.
