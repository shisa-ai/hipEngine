# Strix Halo speculative decode rates

[Timings, commands and draft counts](rates.json) · [Plain release workload](../2026-12-20-gfx1151-release/README.md)

Only speculative generation ran for this refresh. The rates are not paired speedups. On Radeon 8060S, ROCm 10.2.0, clean `ef94355dd`, each public call used one slot, 4,096 context, prefix reuse off, 512 input tokens and 129 greedy outputs with EOS ignored. The median covers 12 rates: three visits after a warmup for each of code, English, Japanese and mixed Japanese/English. Decode counts 128 transitions after the first prediction. The JSON includes per-category ranges because acceptance varies by prompt.

The drivers adapt the [release scripts](../2026-12-20-gfx1100-release/) to `hip_gfx1151`. Ornith and Dense use native NextN. Inkling uses serial DSpark verification, timed after the initial selection. Muse uses the DFlash2 provider’s decode timer after prompt processing, with a four-candidate budget and prompt lookup. Qwen4 uses its Q8 head and times from the first provider yield. Gemma 4 uses the Q8 assistant with a four-candidate budget and times from the first target forward pass’s return. All measured requests proposed drafts and reproduced the same output IDs across repeats of each prompt. No separate logits, quality or plain-generation runs were made.

Flash-Next used its [Q8 head](../2026-08-28-qwen38-flash-next-mtp-q8-sidecar.json) with up to three candidates. The median was 37.53 tok/s. Timing varied across repeats despite identical draft counts and outputs per prompt. The largest spread was on Japanese (30.41–37.33 tok/s). The [October rate](../2026-10-19-gfx1151-flashnext-topline/README.md) included prefill and used 64 outputs, so the difference is not a measured speedup.

## Other cells

- [NemoChonk adaptive MTP](../2026-12-19-nemochonk-mtp-final-bench.json) uses the existing 24-token median, not a 512-input release request. [PARO](../2026-12-20-gfx1151-paro-mtp/README.md) uses the existing 18-prompt streaming result.
- Qwen3.6-35B-A3B `UD-Q4_K_M` measured 68.32 tok/s with explicit NextN drafting and 79.04% draft acceptance. The plain generation columns use a different file without NextN tensors. The [July UD result](../2026-07-19-gfx1151-llama-compat-native-cycle-transfer.json) used `llama-compat` arithmetic and matches the SHA-256 of [Unsloth’s MTP GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf). The ordinary and MTP repositories use the same filename for different weights.
- Laguna requires the matching safetensors drafter, not the available GGUF. Its [July DFlash timings](../2026-07-23-gfx1151-laguna-dflash-category-economics-post-prefill.json) remain historical. A dash does not necessarily mean that drafting is unsupported.
