# Strix Halo speculative decode rates

[Timings, commands and draft counts](rates.json) · [Plain release workload](../2026-12-22-gfx1151-release/README.md) · [Environment manifest](environment.json)

Only speculative generation ran for this refresh. The rates are not paired speedups. On Radeon 8060S (`gfx1151`), Ryzen AI MAX+ 395, TheRock 10.2 Python 3.12.13, ROCm 10.2.0, HIP version: 7.17.26434-0000000, Linux 7.3.8-1-cachyos, clean `584b2081b`, each public call used one slot, 4,096 context, prefix reuse off, 512 input tokens and 129 greedy outputs with EOS ignored. The median covers 12 rates: three visits after a warmup for each of code, English, Japanese and mixed Japanese/English. Decode counts 128 transitions after the first prediction. The JSON includes per-category ranges because acceptance varies by prompt.

| Model | Quant | Mode | Decode tok/s | Acceptance | Peak GiB (device + anon) |
| --- | --- | --- | ---: | ---: | ---: |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | MTP (NextN) | **60.5** | 73.0% | 27.73 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | MTP (Q8 head) | **64.1** | 49.3% | 30.17 |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | DFlash2 | **36.8** | 66.2% | 18.98 |
| Inkling 2 Mini | UD-Q4_K_M | DSpark | **34.8** | 96.9% | 17.25 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | MTP (NextN) | **27.5** | 65.7% | 26.09 |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | Assistant (Q8) | **78.9** | 71.5% | 33.68 |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | MTP (Q8 head) | **43.3** | 67.3% | 87.81 |
| Qwen3.6-35B-A3B | UD-Q4_K_M | MTP (NextN) | **67.2** | 71.4% | 28.49 |

The drivers are committed in this directory and recorded in `rates.json`: Ornith and Dense use native NextN; Inkling uses serial DSpark verification, timed after the initial selection; Muse uses the DFlash2 provider's decode timer after prompt processing, with a four-candidate budget and prompt lookup; Qwen4 uses its Q8 head and times from the first provider yield; Gemma 4 uses the Q8 assistant with a four-candidate budget and times from the first target forward pass's return; Flash-Next uses its Q8 head with up to three candidates. All measured requests proposed drafts and reproduced the same output IDs across repeats of each prompt. No separate logits, quality or plain-generation runs were made. Peak is sampled VRAM plus GTT usage across the device plus the process's anonymous resident memory, not allocator peak.

## Changes from the 2026-12-20 refresh

Displayed medians, not paired speedups.

| Model | Previous decode → new |
| --- | ---: |
| Ornith 1.5 35B-A3B | 61.6 → **60.5** (-1.8%) |
| Qwen4-35B-A3B | 57.4 → **64.1** (+11.7%) |
| Muse Glimmer 1.5 30B | 36.7 → **36.8** (+0.2%) |
| Inkling 2 Mini | 34.8 → **34.8** (-0.2%) |
| Qwen3.8-27B Dense | 27.0 → **27.5** (+1.9%) |
| Gemma 4 26B-A4B | 68.7 → **78.9** (+14.9%) |
| Qwen3.8 Flash-Next | 37.5 → **43.3** (+15.2%) |
| Qwen3.6-35B-A3B | 68.3 → **67.2** (-1.6%) |

## Other cells

- [NemoChonk adaptive MTP](../2026-12-22-gfx1151-nemochonk-bench.json) uses the 24-token median (63.25 tok/s), not a 512-input release request. [PARO](../2026-12-20-gfx1151-paro-mtp/README.md) uses the existing 18-prompt streaming result.
- Qwen3.6-35B-A3B `UD-Q4_K_M` uses the explicit NextN MTP file and the release workload; the plain generation columns use a different file without NextN tensors. The [July UD result](../2026-07-19-gfx1151-llama-compat-native-cycle-transfer.json) used `llama-compat` arithmetic and matches the SHA-256 of [Unsloth’s MTP GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf). The ordinary and MTP repositories use the same filename for different weights.
- Laguna requires the matching safetensors drafter, not the available GGUF. Its [July DFlash timings](../2026-07-23-gfx1151-laguna-dflash-category-economics-post-prefill.json) remain historical. A dash does not necessarily mean that drafting is unsupported.

## Reproduce

Use a clean checkout of `584b2081b` with the hermetic TheRock 10.2 environment; `scripts/run_gfx1151_bench.sh` implements the wrapper. The `command` arrays in `rates.json` give the exact script arguments for each model. Choose a fresh destination for each run.
