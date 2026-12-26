---
status: current
owns: NemoChonk Flash 422B ternary GGUF support on gfx1151: text generation, serving, memory, measured speed and quality, and limits.
---
# NemoChonk Flash 422B, ternary GGUF

hipEngine runs [TernaryNet's ternary GGUF](https://huggingface.co/TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF)
of Mistral's NemoChonk Flash 422B-A24B on Strix Halo (`gfx1151`). It loads the
three shards directly. The chat format, tools and reasoning controls are those of
[NemoChonk Nano](MODEL-NEMOCHONK.md).

## Generate

```python
from hipengine import LLM, SamplingParams

llm = LLM("/models/gguf/TernaryNet-T-NemoChonk-Flash-422B")
try:
    print(llm.generate("The capital of Japan is", SamplingParams(temperature=0, max_tokens=16))[0])
finally:
    llm.close()
```

`hipengine serve --model <directory>` serves it to up to eight requests at once.
Read the `LICENSE.md` that comes with the model before offering it to others.

## What stays in memory

| Part | Format | Notes |
| --- | --- | --- |
| Routed experts | ternary `T3_2`, some `U9_2` | 512 per block, 10 used per token |
| Attention, shared experts, dense and routing layers | ternary `U27_1` | |
| Embedding and output head | Q6_K | |
| KV cache and sparse-attention index | FP8 | about 62 MiB per 8,192 tokens |

The weights take 97.7 GiB. With eight request slots, the GPU uses 104.4 GiB at
a context of 32,768 tokens and 106.6 GiB at 131,072. Use a machine with 128 GB
and let the GPU address 120 GiB of it. Without `--max-context-tokens` the server
picks a [length that fits](../API.md#context-length).

Requests and stored prefixes share the KV pool. It holds every slot at full
context, and at least four contexts while the prefix cache is on, up to 4 GiB
(about 540,000 tokens), or one full context if that is larger. A request reserves
its prompt and output limit, and waits in the queue until that much is free.
Each stored prefix also keeps 59 MB of recurrent state. All of them together use up
to a quarter of the memory that is free once the model is loaded.
A new request joins the ones already generating. While its prompt runs, each
512-token step pauses their replies for up to 1.3 s.

Requests that generate together share the reads of the dense weights, but mostly
use different experts. All of them together, after 300-token prompts at `a98cfec93`:

| Requests | 1 | 2 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode, tok/s | 15.9 | 27.1 | 41.9 | 48.7 | 53.4 |

## Speed

Measured 2026-12-25 on Strix Halo (Radeon 8060S) at `6141da776`: one request, prefix
cache off, medians of 12 runs over four categories
([rates](../../benchmarks/results/2026-12-25-gfx1151-nemochonk-release/rates.json),
[prompt lengths](../../benchmarks/results/2026-12-25-gfx1151-nemochonk-prefill-lengths.json)).
The fork is TernaryNet's llama.cpp at `ce0c72e` with its HIP backend on the same
machine, measured with `llama-bench`, which uses random tokens.

| Workload | hipEngine | TernaryNet's fork |
| --- | ---: | ---: |
| Prompt, 512 tokens | 437.5 tok/s | 208.1 tok/s |
| Prompt, 1,024 tokens | 520.1 tok/s | not measured |
| Prompt, 4,096 tokens | 628.3 tok/s | 229.3 tok/s |
| Decode, short prompt | 15.3 tok/s, after 512 tokens | 14.0 tok/s, first 32 tokens |
| Decode after 4,096 tokens | 15.4 tok/s, at `a40b4ce4c` | 13.0 tok/s |

The context setting barely changes speed: 4,096-token prompts run at 641 tok/s
with a context of 8,192 and at 625 with 262,144.

Prompts run in calls of 4,096 tokens until another request generates, and of 512
tokens from then on. Through the server, six short requests at once produced 498
tokens in 11.1 s, and eight produced 664 in 13.3 s (`a98cfec93`).

## Quality

There is no `strict` profile for this format, so the fork is the reference
([results](../../benchmarks/results/2026-12-25-gfx1151-nemochonk-flash.json)):

- **Likelihood:** 0.0002 ± 0.0029 nats/token apart over 1,533 positions. The most
  likely token is the same at 97.3% of them.
- **Retrieval:** 16 of 16 answers from prompts of 6,500 to 14,100 tokens, and 4 of
  4 from a prompt of 44,848 tokens.
- **Kernels:** each product is tested against a float64 reference.

No task battery has been run on this checkpoint.

## Limits

- **Longest real prompt tested:** 44,848 tokens. The model is published for 1M.
- **Streaming:** chat replies with `logprobs` arrive in one piece when they are
  complete. Without it, reasoning, text and tool arguments arrive as generated.
- **Images and drafting:** the GGUF has no vision tower or draft head.
- **Hardware:** `gfx1151` only.
