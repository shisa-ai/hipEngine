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

## Drafting and images

The ternary GGUF has neither a draft head nor a vision tower. Both come as
separate files, made by others from Mistral's checkpoint:

| File | Size | Adds |
| --- | ---: | --- |
| [MTP](https://huggingface.co/magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF) (BF16, experts MXFP4) | 6.5 GB | one to five drafts per step |
| [mmproj](https://huggingface.co/magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF), BF16 | 3.4 GB | images in any message |

Put them in the model's folder, or in a folder beside it whose name says `MTP` or
`mmproj`. They are found by their contents. `--vision-model` names a vision
file elsewhere. On `gfx1151` the server drafts greedy requests while at most four
slots are occupied. With a fifth, automatic requests decode plainly until a
slot frees up and the draft head catches up. Queued requests do not count.
To ask for drafts even above this limit, use `"speculative_mtp": true` or
`SamplingParams(speculative_mtp=True)`. Explicit batches can use all configured
slots. Use plain decoding for logprobs, tools or a JSON schema.
Prompts with images draft too. A lone greedy request gave the same text with and without
it in every run. Two at once sometimes part from the plain text where two tokens are almost
equally likely: 0.05 nats apart in the cases we looked at.

A request drafts on while the head finds its drafts likely. Requests that draft
together share one check per step, and its rows go to the likeliest drafts of
all. An explicit `--speculative-candidate-budget` (at most 3) is a fixed depth.

The target can check up to 32 rows together. During verification it multiplies
its dense ternary weights by up to eight rows at a time, in the same order as
plain decoding. The wider product used for prompts can change the winning token.
Attention and routed experts still process the whole check together.

For one user, pin one slot and let the server size the context:

```bash
hipengine serve --model /models/gguf/TernaryNet-T-NemoChonk-Flash-422B \
  --max-active-requests 1
```

Check `context.effective_max_context_tokens` on `/ready` for the selected
length. An explicit `--max-context-tokens` bypasses the memory check.

Measured 2026-12-29 on a Strix Halo desktop at about 2.9 GHz and
140 W, one greedy request through the served loop, context 32,768 or less:

| Workload | Plain | Three drafts | Default depth |
| --- | ---: | ---: | ---: |
| Decode, twelve prompts, 256 tokens each | not run | 24.99 tok/s | 26.32 tok/s |
| Decode, six of them, 128 tokens each | 15.65 tok/s | 26.37 tok/s | not run |
| Reading 8,192 tokens | 601 tok/s | 551 tok/s | same |

The default depth was faster on 11 of the 12 prompts and 2.7% slower on the arithmetic one.

Images on the same desktop, 2026-12-31, context 8,192. The first token includes the
encoder and reading the image's tokens:

| Image | Prompt tokens | Encoder | First token |
| --- | ---: | ---: | ---: |
| 560x448 | 352 | 0.20 s | 1.0 s |
| 896x896 | 1,072 | 0.8 s | 3.0 s |
| 1540x1540 | 3,096 | 3.3 to 3.6 s | 8.8 to 9.2 s |

Before that day the encoder took 0.74, 2.5 and 12.7 s.

The laptop measurements used the same chip with `--max-context-tokens 262144`.
They ran on 2026-12-29 at `03a3d6064` with the
[benchmark script](../../scripts/bench_nemochonk_flash.py)'s prompts, arms
alternating. The profile was `accelerator-performance`, but the chip was held to
45 W and the GPU to about 1.4 GHz. Compare these rates only with each other:

| One request, greedy | Plain | Three drafts |
| --- | ---: | ---: |
| Decode, six prompts, 128 tokens each | 12.00 tok/s | 15.97 tok/s |
| Reading 8,192 tokens | 325 tok/s | 303 tok/s |

1.66 of 3 drafts are accepted per step. The image encoder took 0.8 s at 560x448 and
2.7 s at 896x896, before it became 3 to 4 times as fast on 2026-12-31. The 14.7 s noted at
1540x1540 fit the encoder alone as well.

That server uses 114.4 GiB with the draft head and 117.7 GiB after the first image.
A prompt of 250,067 tokens took it to 119.98 of the 120 GiB and left 0.9 GiB of
system memory. At 35 W it took 23.5 minutes to read: 133 tok/s at its end, 116 with
the draft head. A fact placed 40% into it was found. An answer of 128 tokens to the
stored prompt then took 15.4 s with drafts and 19.7 s without. Close other programs
before running at this size.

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
uses the smaller of available system and GPU memory. It counts the discovered
weights (including the draft head and vision tower), shared KV pool, per-slot
recurrent and rollback state, and reserves space for scratch and saved prompts.
It starts with eight slots and reduces the count if necessary to fit 8,192
tokens. `--max-active-requests` pins the count. If even the minimum window
does not fit, startup fails before uploading the weights. An explicit context
length bypasses this estimate.

Requests and stored prefixes share the KV pool. The server aims for one full
context per slot, with a minimum of four contexts while the prefix cache is on.
It caps the target pool at 4 GiB (about 540,000 tokens) or one full context,
whichever is larger. The draft head gets a matching page count. A request reserves
its prompt and output limit, and waits in the queue until that much is free.
Each stored prefix also keeps 59 MB of recurrent state. With automatic context
sizing the server sets aside at most 1 GiB for saved prefixes, separate from
the shared KV pool. An explicit context uses the ordinary prefix-cache budget.
A new request joins the ones already generating. While its prompt runs, each
512-token step pauses their replies for up to 1.3 s.

Requests that generate together share the reads of the dense weights, but mostly
use different experts. All of them together, after 300-token prompts at `a98cfec93`:

| Requests | 1 | 2 | 4 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode, tok/s | 15.9 | 27.1 | 41.9 | 48.7 | 53.4 |

## Speed

Measured 2026-12-28 on Strix Halo (Radeon 8060S) at `f38178a37`: one request, prefix
cache off, medians of 12 runs over four categories
([rates](../../benchmarks/results/2026-12-28-gfx1151-release/README.md),
[prompt lengths](../../benchmarks/results/2026-12-28-gfx1151-prefill-lengths.md)).
The fork is TernaryNet's llama.cpp at `ce0c72e` with its HIP backend on the same
machine, measured with `llama-bench`, which uses random tokens.

| Workload | hipEngine | TernaryNet's fork |
| --- | ---: | ---: |
| Prompt, 512 tokens | 439.7 tok/s | 208.1 tok/s |
| Prompt, 1,024 tokens | 522.8 tok/s | not measured |
| Prompt, 4,096 tokens | 627.6 tok/s | 229.3 tok/s |
| Decode, short prompt | 16.1 tok/s, after 512 tokens | 14.0 tok/s, first 32 tokens |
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

- **Longest real prompt tested:** 250,067 tokens, once. The model is published for 1M.
- **Streaming:** chat replies with `logprobs` arrive in one piece when they are
  complete. Without it, reasoning, text and tool arguments arrive as generated.
- **Images:** tested on one drawing and one rendered page. No visual benchmark has been run.
- **Hardware:** `gfx1151` only.
