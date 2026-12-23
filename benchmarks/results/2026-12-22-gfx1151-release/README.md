# Radeon 8060S single-request measurements

[Results, commands, model revisions and output hashes](rates.json) · [Timing script](halo.py) · [Logit check](finite.py) · [Environment manifest](environment.json)

Clean commit `584b2081b` (two commits after `v0.11.0`: a docs commit and the dense-27B whole-prompt prefill row cap). Host: Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), TheRock 10.2 Python 3.12.13, ROCm 10.2.0, HIP version: 7.17.26434-0000000, Linux 7.3.8-1-cachyos, AC online, `tuned` `accelerator-performance`, CPU governors `performance`, GPU DPM `auto`. Key packages: numpy 2.4.6, scipy 1.18.1, pyyaml 6.0.3, jinja2 3.1.6, packaging 26.2. The full manifest is in [environment.json](environment.json).

These are warm **ordinary generation** rates, not HTTP, prefix reuse or drafting results. Each checkpoint used its own tokenizer and default execution route. PARO and NemoChonk have no registered profile, so their profile and manifest fields are null. All other rows require a production plan without fallback.

| Model | Quant | Prefill tok/s | Decode tok/s | Peak GiB (device + process anon) |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | **2,084.4** | **56.9** | 28.19 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | **2,109.7** | **68.4** | 22.21 |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | **1,904.6** | **60.7** | 22.98 |
| Qwen3.6-35B-A3B | ParoQuant W4 | **1,680.3** | **68.7** | 35.05 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | **603.4** | **12.1** | 24.21 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | **1,039.3** | **18.9** | 83.75 |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | **1,896.4** | **43.0** | 32.32 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | **611.7** | **14.0** | 16.86 |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | **1,428.4** | **44.7** | 67.08 |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | **2,071.6** | **68.5** | 22.22 |

The four categories are code, English, Japanese and mixed Japanese/English. The script takes 512 tokens per category, warms up once per category, then rotates through them three times. The reported rate is the median of the 12 individual rates, not a ratio of summed token counts to summed time. Minima and maxima cover the same 12 calls.

Every call requests 129 outputs with EOS ignored. The first token is predicted from the prompt, leaving 128 decode steps. `wall_s` covers the entire public `generate_detailed` call, excluding tokenization and model loading. Compare that time when the precise split between phases matters:

- Qwen4 and Flash-Next use request phase telemetry. Muse uses its generator's prefill and decode timers. Those timers exclude some host work.
- Other models use the host clock from call entry through the first completed prefill operation and from there to return. The split is recorded by wrapping the relevant runner method. These intervals include host overhead.

The timing script checks greedy output IDs against warmup within each category. An independent run checks finite last-position logits for the code prompt; it does not inspect every decode row or score answer quality. Peak is sampled VRAM plus GTT usage across the device plus the process's anonymous resident memory (the monitor's `RssAnon`), not allocator peak or a minimum memory requirement. The runs used AC power and the performance platform profile.

## Changes from the 2026-12-20 refresh

Displayed medians, not paired speedups; the previous refresh mixed commits and timing scripts for PARO and NemoChonk.

| Model | Quant | Previous prefill → new | Previous decode → new |
| --- | --- | ---: | ---: |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | 2,043.4 → **2,084.4** (+2.0%) | 55.4 → **56.9** (+2.7%) |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | 2,031.7 → **2,109.7** (+3.8%) | 68.5 → **68.4** (-0.1%) |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | 1,818.6 → **1,904.6** (+4.7%) | 60.8 → **60.7** (-0.2%) |
| Qwen3.6-35B-A3B | ParoQuant W4 | 1,675.7 → **1,680.3** (+0.3%) | 68.8 → **68.7** (+0.0%) |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | 578.5 → **603.4** (+4.3%) | 12.2 → **12.1** (-0.2%) |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | 1,016.4 → **1,039.3** (+2.3%) | 18.9 → **18.9** (-0.1%) |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | 1,884.1 → **1,896.4** (+0.7%) | 43.0 → **43.0** (+0.0%) |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | 613.5 → **611.7** (-0.3%) | 13.9 → **14.0** (+0.0%) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | 1,378.3 → **1,428.4** (+3.6%) | 44.6 → **44.7** (+0.3%) |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | 1,990.6 → **2,071.6** (+4.1%) | 68.6 → **68.5** (+0.0%) |

The previous NemoChonk row was measured with `powersave` CPU governors and an inactive `tuned` daemon (its artifact's `host` block records both); this refresh uses the performance state above.

## Reproduce

Use a clean checkout of `584b2081b` with the hermetic TheRock 10.2 environment; `scripts/run_gfx1151_bench.sh` implements the wrapper and records the host manifest. From the checkout root, for example:

```bash
PYTHONPATH=. python3 benchmarks/results/2026-12-22-gfx1151-release/halo.py \
  moe /models/gguf/cross-182329/moe/Qwen3.6-35B-A3B-Q4_K_M.gguf /tmp/moe.json
PYTHONPATH=. python3 benchmarks/results/2026-12-22-gfx1151-release/finite.py \
  moe /models/gguf/cross-182329/moe/Qwen3.6-35B-A3B-Q4_K_M.gguf /tmp/moe-check.json
```

Choose a fresh destination for each run. The `command` arrays give the original script arguments for each model. Qwen4 and Flash-Next need the directory with all shards. Use the recorded checkpoint revision, not a different quantization.
