# Radeon 8060S single-request measurements

[Results, commands, model revisions and output hashes](rates.json) · [Timing script](halo.py) · [Logit check](finite.py)

These are warm **ordinary generation** rates, not HTTP, prefix reuse or drafting
results. Each checkpoint used its own tokenizer and default execution route.
PARO and NemoChonk have no registered profile, so their profile and manifest
fields are null. All other rows require a production plan without fallback.

The four categories are code, English, Japanese and mixed Japanese/English. The script takes 512 tokens per
category, warms up once per category, then rotates through them three times.
The reported rate is the median of the 12 individual rates, not a ratio of
summed token counts to summed time. Minima and maxima cover the same 12 calls.

Every call requests 129 outputs with EOS ignored. The first token is predicted
from the prompt, leaving 128 decode steps. `wall_s` covers the entire public
`generate_detailed` call, excluding tokenization and model loading. Compare
that time when the precise split between phases matters:

- Qwen4 and Flash-Next use request phase telemetry. Muse uses its generator's
  prefill and decode timers. Those timers exclude some host work.
- Other models use the host clock from call entry through the first completed
  prefill operation and from there to return. The split is recorded by wrapping
  the relevant runner method. These intervals include host overhead.

The timing script checks greedy output IDs against warmup within each category.
An independent run checks finite last-position logits for the code prompt;
it does not inspect every decode row or score answer quality. Device peak is
sampled VRAM plus GTT usage across the device, not allocator peak or a minimum
memory requirement. For PARO the monitor also counted the process's anonymous
resident memory, so `peak_device_plus_process_anon_gib` is not comparable to
the other rows' device peaks. The runs used AC power and the performance platform profile.

## Reproduce

Use a clean checkout of `1293eb9f9` with ROCm 10.2.0 except as noted below.
For PARO use `17ea42394` for timing and `c52b58cbb` for the independent
logit check. Only the worklog changed between those revisions. For NemoChonk timing,
use `02c87b724`: the earlier build stopped on the mixed Japanese/English prompt
when a character spanned tokens. The fix changes text decoding, not logits.
Copy the scripts outside the checkout. From the checkout root, for example:

```bash
PYTHONPATH=. python3 /tmp/rel010/halo.py moe /models/gguf/cross-182329/moe/Qwen3.6-35B-A3B-Q4_K_M.gguf /tmp/rel010/moe.json
PYTHONPATH=. python3 /tmp/rel010/finite.py moe /models/gguf/cross-182329/moe/Qwen3.6-35B-A3B-Q4_K_M.gguf /tmp/rel010/moe-check.json
```

Choose a fresh destination for each run. The `command` arrays give the original
script arguments for each model. Qwen4 and Flash-Next need the directory with
all shards. Use the recorded checkpoint revision, not a different quantization.
