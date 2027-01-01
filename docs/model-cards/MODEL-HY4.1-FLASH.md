---
status: current
owns: Hy4.1 Flash INT4 support on gfx1151: text, image and drafted generation, serving, measured speed and quality, and limits.
---
# Hy4.1 Flash

hipEngine runs [`tencent/Hy4.1-flash-INT4`](https://huggingface.co/tencent/Hy4.1-flash-INT4)
from its published safetensors on Strix Halo (`gfx1151`). The production
profile, the DFly2.1 drafter and image input are all on by default. The
older `hy_v4_flash` GGUF is a separate route, described in
[API](../API.md#hy4-flash-text-inference).

## Generate

```python
from hipengine import LLM, SamplingParams

llm = LLM("/models/hf/tencent-Hy4.1-flash-INT4", max_sequence_length=16384)
try:
    print(llm.generate("Write a short greeting.", SamplingParams(temperature=0, max_tokens=64))[0])
    print(llm.generate_multimodal_detailed(
        "Transcribe the table.", "table.png", SamplingParams(temperature=0, max_tokens=400)).text)
finally:
    llm.close()
```

`hipengine serve --model <directory>` serves the same model, with streaming,
tool calls, structured output, reasoning on (`high`) or off, and
[images in any message](../API.md#images-in-a-conversation).

## What stays in memory

| Part | Format | Size |
| --- | --- | ---: |
| Routed experts | native INT4, group 128, never requantized | 76.6 GB |
| Attention and shared projections | FP8 converted to Q8_0 | 6.6 GB |
| Embedding, output head, other BF16 | BF16 | 1.5 GB |
| Drafter | Q8_0 and BF16 | 1.3 GB |
| Vision tower, loaded with the first image | | 0.9 GB |
| Engram tables | read from the SSD for each token | 126.7 GB on disk |

Keep the checkpoint on a fast local SSD. The latent KV cache is FP32.

## Speed

Measured 2026-12-27 on Strix Halo (Radeon 8060S) with
[`hy41_bench.py`](../../scripts/hy41_bench.py): 129 greedy tokens, one request,
one warmup, medians of three runs, no reused prompts. Rates average the prompts
of each row ([results](../../benchmarks/results/2026-12-27-gfx1151-hy41-tuned-flash.json)).

| Prompt | Prefill | Decode, drafter off | Decode, drafter on | Range, drafter on |
| --- | ---: | ---: | ---: | ---: |
| 10 chat turns, 48-91 tokens | 223 tok/s | 19.3 tok/s | 34.8 tok/s | 27.5-48.0 |
| 3 prompts, about 520 tokens | 784 tok/s | 18.8 tok/s | 30.8 tok/s | 25.1-35.7 |
| 3 prompts, about 2,060 tokens | 1,105 tok/s | 17.9 tok/s | 32.8 tok/s | 28.3-40.8 |
| 3 prompts, about 4,100 tokens | 1,157 tok/s | 17.9 tok/s | 33.5 tok/s | 31.4-35.2 |

[Prompts of exact lengths](../../benchmarks/results/2026-12-27-gfx1151-hy41-tuned-prefill-lengths.json)
run at 836 tok/s for 512 tokens, 1,028 for 1,024, 1,146 for 4,096 and 1,132 for 16,384.
Their text repeats. In single comparisons, text whose Engram rows are not cached
yet and wait for the SSD ran at 1,134-1,144 tok/s instead of 1,160 at 4,096 tokens,
and a chunk that follows 122,880 tokens at about 1,010.

On the [release workload](../../benchmarks/results/2026-12-27-gfx1151-hy4-release/rates.json),
decode after 512 tokens is 19.0 tok/s with the drafter off and
[37.7 with it on](../../benchmarks/results/2026-12-27-gfx1151-hy41-mtp/rates.json) (31.0-47.9).
Those prompts repeat a short text, which can favour drafting.

Plain decode is limited by memory bandwidth: almost all of a pass reads
weights. For scale, llama.cpp (Vulkan, `c94333133`) ran the older Hy4 Flash
Q4_K_M GGUF on the same machine at 342 and 330 tok/s prefill for 512 and 2,048
tokens and 19.3 tok/s decode, without a drafter. hipEngine runs that file at
[698 tok/s for 512 tokens, 713 for 4,096](../../benchmarks/results/2026-12-27-gfx1151-hy4-gguf-prefill-lengths.json)
and 18.4 decode. Its [quality](../../benchmarks/README.md#hy4-flash-q4_k_m--radeon-8060s)
is measured separately.

### Follow-up turns

Prompt chunks are kept between requests
([how it works](../API.md#hy4-prefix-reuse)). Measured 2026-12-25 through the
server app, one agent conversation, whole request including a short answer:

| Request | Prompt | Reused | Time |
| --- | ---: | ---: | ---: |
| First turn | 7,055 | 0 | 19.5 s |
| Third turn | 7,431 | 7,168 | 1.5 s |
| Third turn, `--prefix-cache off` | 7,431 | 0 | 18.9 s |
| New chat, same system prompt | 7,050 | 6,656 | 2.9 s |

With a 3,300-token prompt, logits after a restored prefix equal those of a cold
prefill bit for bit, including 24 further decoded tokens.

## Quality

The [model-quality gate](../EXECUTION-PROFILES.md#42-model-quality-gate-at-promotion-not-per-iteration)
passes for `production` against `strict`
([report](../../benchmarks/results/2026-12-27-gfx1151-hy41-flash-quality-52-texts.json)):

- **Likelihood:** 0.0005 ± 0.0020 nats/token better than `strict` over 52
  texts, no more than rounding. The worst category is code, 0.0017 ± 0.0017
  worse (limit 0.02).
- **Retrieval:** 16 of 16 answers in English and Japanese prompts of 6,552 to
  14,885 tokens, as for `strict`.
- **Repeats:** three identical runs, all finite.

The gate scores answers. Over every position of 24 prompts of 4,096 tokens, the
prefill kernels of 2026-12-26 are 0.0026 nats/token worse than those they
replaced: 0.0011 ± 0.0003 on code and 0.0040 ± 0.0040 on documentation
([report](../../benchmarks/results/2026-12-26-gfx1151-hy41-prefill-nll.json)).

Real images were checked by hand: an 8-row table transcribed exactly, two
Japanese sentences copied correctly, and three shapes located correctly. No
vision benchmark has been run. The gate compares two hipEngine profiles; no
other engine has scored this checkpoint.

## Limits

- **Context:** up to the published 1,048,576 tokens. Memory is the real limit.
  The model uses 88 GiB, and a request adds 6 GiB at 131,072 tokens or 10 GiB at
  262,144. A request that does not fit fails with an out-of-memory error. Without
  `--max-context-tokens` the server picks a
  [length that fits](../API.md#context-length).
- **Longest real prompt tested:** 193,297 tokens through the server on
  2026-12-26, with a 262,144-token window. The first token came after 256 s
  (756 tok/s). A follow-up reused 193,024 tokens and took 1.5 s. Both answers
  recalled a code word from the prompt.
- **Requests:** up to eight at once, four by default. From three on, they decode
  together in one pass without drafts. Two take turns with their own drafts,
  which is faster. An answer without drafts has the same bits alone and in
  company. Code prompts reach 36, 35, 42 and 53 tok/s for one, two, four and
  eight requests ([single runs](../../benchmarks/experiments/2027-01-01-hy41-shared-steps-bNGeMOTx5PzX.md)). A request
  that finds no memory for its conversation waits for the others.
- **Images:** no continuation handles. Video input raises
  `NotImplementedError`.
- **Drafting:** greedy and sampled requests both check every token with the
  full model. Drafted and plain greedy text can differ, because a pass over
  several rows rounds differently from a pass over one.
- **Hardware:** `gfx1151` only.
