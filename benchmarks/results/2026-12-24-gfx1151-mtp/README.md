# Qwen3.8-27B speculative decode rates, Strix Halo

[Timings, commands and draft counts](rates.json) · [Controls](controls.json) · [Environment manifest](environment.json)

Radeon 8060S (`gfx1151`), Ryzen AI MAX+ 395, TheRock 10.2, ROCm 10.2.0, Linux
7.3.8-1-cachyos. The workload matches the
[2026-12-22 refresh](../2026-12-22-gfx1151-mtp/README.md): one slot, 4,096
context, prefix cache off, 512 input tokens, 129 greedy outputs, EOS ignored.
Medians cover three visits after a warmup for each of four categories. Decode
counts 128 transitions after the first token.

| Qwen3.8-27B `Q4_K_M` | Decode tok/s | Code | English | Japanese | Mixed | Acceptance | Peak GiB (device + anon) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MTP (NextN) | **29.4** | 33.4 | 28.6 | 26.5 | 30.1 | 63.9% | 26.44 |
| DFlash2 | **32.4** | 41.2 | 31.9 | 21.2 | 32.9 | 56.5% | 36.13 |
| Plain | 12.2 | 12.2 | 12.2 | 12.2 | 12.2 | — | 24.19 |

MTP was 27.5 tok/s on 2026-12-22 (+6.6%). Its output token IDs are unchanged for
all four prompts. The gain comes from drafting two more tokens when the first
three look right. DFlash2 is faster except on the Japanese prompt, and uses
about 10 GiB more memory. Rates are independent runs, not paired speedups.

The controls repeat the previous plain and Qwen4-35B-A3B runs. Every median moved
by at most 0.2% and every output ID matched, so the other rows were not rerun.
Final logits were finite for both models.

MTP and the controls ran at clean `7584a08de`, DFlash2 at clean `b38466254`.
Only this directory's driver differs between them.

## Reproduce

Run the `command` arrays in `rates.json` and `controls.json` through
`scripts/run_gfx1151_bench.sh` from a clean checkout, with a fresh destination.
The DFlash2 drafter is `z-lab/Qwen3.8-27B-DFlash2` at `50307d4c`.
