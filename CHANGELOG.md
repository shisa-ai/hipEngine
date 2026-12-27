# Changelog

All notable user-facing changes for hipEngine releases are documented here.

This changelog is for package/API releases. Performance rollup history remains in
[`benchmarks/CHANGELOG.md`](benchmarks/CHANGELOG.md), with detailed benchmark
evidence under [`benchmarks/results/`](benchmarks/results/).

## v0.13.0 - 2026-12-28

This release was tested on Radeon 8060S (`gfx1151`), Radeon Pro W7900 and RX 7900 XTX
(`gfx1100`). Speeds are for one request unless noted.

### Before you upgrade

- **The Loom compiler installs by default.** Qwen4-35B-A3B needs it for its fastest kernels
  and ran slower without saying so. On a Radeon 8060S it now reads prompts of 4,096 tokens
  5 % faster, and text can differ from before within rounding. This applies to x86-64 Linux
  with Python 3.12 or newer.
  On systems older than glibc 2.39, install from source with Python 3.11
  ([details](docs/LOOM.md)).
- **Longer context by default.** Hy4.1, Laguna, Maple, Muse Glimmer, Gemma 4, NemoChonk
  and VibeVoice started with 4,096 to 32,768 tokens unless you asked for more. They now
  start with the model's full length, or as much as half of the free memory holds. Set
  `--max-context-tokens` to use less memory. See
  [Context length](docs/API.md#context-length).
- **What ends an answer is no longer in its text.** `LLM.generate()` left the end token
  (`<|im_end|>`) or your stop in the text for Qwen, NemoChonk, Maple and Inkling 2;
  streams did not. `generated_token_ids` still has every token.
- **One rule for the end of an answer.** `min_tokens` holds back only the model's end
  token, and a stop that you name always ends the answer. The model's end token is reported
  as `eos` by all but Gemma 4 and Muse Glimmer. `matched_stop` names your stop string in
  streams too. NemoChonk servers accept `min_tokens`.
- **One rule for seeds.** A seed now draws the same numbers with the GPU sampler, the
  host sampler, MTP and DFlash2, so the text rarely depends on how the server runs a
  request. Seeds that were sampled on the host or drafted by DFlash2 give new text once.
  Gemma 4 keeps its own random numbers.
- **Full context.** The error now uses OpenAI's words, "maximum context length is N
  tokens", which agents recognize to shorten a conversation.

### New

- **NemoChonk Flash 422B on Radeon 8060S.** hipEngine runs TernaryNet's 105 GB ternary
  GGUF, for text, tools and structured output. On a 4,096-token prompt it reads
  628 tok/s and then generates about 16 tok/s. See the
  [model page](docs/model-cards/MODEL-NEMOCHONK-FLASH.md).
- **NemoChonk Nano on `gfx1100`.** It now also runs on a Radeon Pro W7900. Experts that do
  not fit on the card stay in system memory, and the ones in use are kept on the card.
- **Qwen4-35B-A3B with 256Ki context on 24 GB.** The `UD-IQ3_XXS` quantization now runs
  with its full 262,144 tokens on an RX 7900 XTX, with room for the DFlash2 drafter. The
  server failed to start with this file before. Two faults that could give wrong text are
  fixed too: weights damaged while loading a large model, and an old token returned when
  the same prompt was sent twice. See [Context length](docs/API.md#context-length).
- **Full model length.** Several models stopped far below the length they were published
  with: Hy4.1 Flash at 131,072 of 1,048,576 tokens, Laguna S 2.1 at 4,096 of 262,144,
  YuE2 at 16,000 of 24,576, and VibeVoice at 16,000 of 65,536 or 131,072. Gemma 4 with
  INT8 history and some Llama models stopped near 15,800. Now memory is the only limit.
- **Images anywhere in a chat.** Hy4.1 Flash, Muse Glimmer and NemoChonk Nano read images
  in any message, also with streaming and tools, so agents can return screenshots.
  PNG, JPEG, WebP and GIF work. See
  [Images in a conversation](docs/API.md#images-in-a-conversation). Pillow is now a
  required package.
- **Requests with the same system prompt share it.** Before, a prompt was reused only by
  its own continuation. On `gfx1151`, the third request behind a system prompt of about
  2,600 tokens starts after 0.6 to 1.1 s instead of 3 s on Qwen3.6-35B-A3B.
- **Dense Llama catches up.** The model reuses prompts, streams, and honors stop
  sequences and `logprobs`.
- **Live NemoChonk chat.** Streamed chat replies now send reasoning, text and
  tool-call arguments as they are generated. They used to arrive in one piece at the
  end. Streamed `logprobs` were missing for NemoChonk, Gemma 4, Muse Glimmer and
  Inkling 2 chat; they are now sent with the complete reply.
- **A stuck server says why.** If nothing finishes for 30 seconds while a request runs, the
  log shows `REQUEST_STUCK` with the request and what it waits for.

### Faster

- **Qwen4-35B-A3B reads prompts faster on Radeon RX 7900 and Pro W7900.** With `UD-IQ3_XXS`,
  512 tokens are read at about 3,300 instead of 2,970 tokens/s on a W7900.
- **Qwen4-35B-A3B reads short prompts faster.** On a Radeon 8060S, prompts of 384 and 500
  tokens are read 15 and 18 % faster, at 1,689 and 1,849 tokens/s. Prompts of 512 tokens
  and more are unchanged. Text can differ from before within rounding.
- **Qwen 4 drafts faster on Radeon 8060S.** The server's default drafts are checked
  with less work on the CPU. Answers of 256 tokens came out 9 to 22 % faster on
  Qwen4-35B-A3B, with prompts of about 440 and 2,700 tokens. How much depends on the power
  the machine allows. Past about 2,000 tokens of context, a text can differ from before.
- **Long Qwen 4 conversations start faster.** Past 4,096 tokens each turn read up to
  4,096 tokens again. In a conversation of six turns with drafts on `gfx1151`, the long
  turns now take 2.1 s instead of 5.2 to 5.7 s. A recorded coding session of 32 requests on
  Qwen4-35B-A3B takes 84 s instead of 107 s.
- **NemoChonk Nano writes faster on Radeon 8060S.** After a prompt of 512 tokens it decodes
  at 52.7 instead of 44.7 tokens/s. With drafts, a short answer comes at 71 instead of 63.
- **Hy4.1 Flash reads prompts faster.** On a Radeon 8060S, prompts of 4,096 tokens are
  read at 1,146 instead of 939 tokens/s, and those of 16,384 at 1,132 instead of 888.
- **Drafting is faster again with Qwen3.8-27B `UD-Q4_K_M` and `UD-Q4_K_S`.** Since 0.12.0,
  confident drafts were checked by a slow kernel. On a Radeon Pro W7900 the two decode at 44 and
  41 tokens/s instead of 36 and 32. Files with other IQ weights gain too.
- **Qwen3.8 27B drafts for several requests together.** With the Q4_K_M file on a default
  server on `gfx1151`, two requests at once decode 1.35 times as fast, three 1.12 times and
  four 1.18 times.
- **Qwen GGUF servers remember more conversations.** They kept one finished prompt per
  request slot, so eight agents on a default server reused nothing. Now the limit is a
  quarter of the free memory. In that test on `gfx1151`, the second turn of about 2,600
  tokens starts after 2.1 s instead of 11.6 s on Qwen 3.8 27B.
- **NemoChonk remembers longer conversations.** With one request slot, two conversations
  of 50,000 tokens that take turns on Nano now start after 1.6 s instead of 23 s on
  `gfx1151`. Stored prompts can use up to a quarter of the free memory instead of 1 GiB.
  When it runs out, earlier turns of a conversation go before instructions that several
  conversations share.
- **Long answers stay fast.** For each new token, a stream decoded the whole answer again
  for its text. On a Radeon Pro W7900, streams of 3,000 tokens now take 13 % less time per
  token on Qwen 4, or 6 % with drafts. NemoChonk's of 6,000 tokens take 5 % less with
  drafts. The text is the same.
- **Faster NemoChonk prompts when serving.** With several request slots, a prompt
  now runs in large steps unless another request is generating.
- **NemoChonk requests run together.** A new request now joins while others
  generate. It used to wait until they had finished.
- **Faster NemoChonk Flash with several requests.** Two requests together decode at
  27.1 tok/s instead of 20.6, and eight at 53.4 instead of 47.8, on `gfx1151`.
- **NemoChonk shares its memory between requests.** They use one KV pool, so a long
  request can use room that others do not need. Requests that do not fit yet wait in the
  queue.

### Fixed

- **Qwen 4 no longer blocks the GPU beside other work.** A kernel of the Qwen 4 models
  could start only with the whole GPU to itself. Beside another program that used the GPU,
  both could stop for minutes or for good. This affects 0.10.0 to 0.12.1. Decoding without
  drafts is 1 to 4 % slower on `gfx1151`. With drafts, the server's default, the speed is
  the same.
- **More Radeon 8060S stalls are recovered.** Since 0.12.0 hipEngine restarts compute queues
  that stop responding. This now also covers Loom kernels, graphs and memory fills.
- **Fixed: HTTP 500 on long follow-ups.** From v0.11.0 on, a later turn of a conversation
  past 8,192 tokens could fail on Qwen3.6-35B-A3B. From v0.9.0 on, prompts of more than
  4,096 tokens failed with DMS and drafts.
- **Fixed: one timeout could fail other requests.** When a request with drafts was
  cancelled or reached its deadline just after a drafting step had finished, the server
  answered every request in that step with HTTP 500. Now only that request ends.
- **Fixed: refused prompts with the prompt cache on.** When KV memory was short, a Qwen
  GGUF server could answer a long prompt with HTTP 429 because its free memory was not in
  one piece. It now uses the pieces.
- **Qwen GGUF servers on 24 GB cards.** The memory plan now counts what drafts need, so a
  server on an RX 7900 XTX has room for its requests again.
- **Hy4 keeps memory free.** Stored prompts of Hy4 and Hy4.1 Flash now leave 8 GiB of
  system memory. Before, a long conversation could use all of it, and Linux then ended
  other programs. A request that does not fit fails with an out-of-memory error.
- **Long waits no longer cut a stream.** A stream with nothing to send for 15 seconds
  sends a comment line. Some agents close a reply after 300 silent seconds.
- **Fixed: tool-call arguments in another order.** NemoChonk, Hy4, Qwen 4 and Inkling 2
  could only write arguments in the order in which the tool declares them. NemoChonk
  could run on until the token or time limit, and Hy4 left the argument out.
- **Fixed: refused NemoChonk tool calls.** Text after a tool call ended the reply with the
  error `invalid_tool_call`. The reply now ends after its calls.

### Upgrade

```bash
python -m pip install --upgrade hipengine==0.13.0
```

## v0.12.1 - 2026-12-26

This release contains one fix. It was tested on Radeon 8060S (`gfx1151`) only.

- **Fixed: sampled requests got greedy text on Qwen GGUF servers that draft.** After the
  first token, temperature, top-p and seed had no effect. Upgrade if you serve
  Qwen3.8-27B or Qwen3.6-35B-A3B GGUF with MTP. Releases v0.6.0 to v0.12.0 contain
  the defect. It happened when all of these were true:
  - the server had more than one request slot, which is the default;
  - the request drafted with MTP, which Qwen3.8-27B does by default;
  - no other request was drafting at the same time.

  Greedy requests, requests that drafted together and servers with one slot were not
  affected. If you cannot upgrade, send `"speculative_mtp": false` with sampled requests,
  or start the server with `--speculative-mtp-serving off`.

- **Withdrawn: the sampled MTP speed of 21 September.** The benchmark history gave
  20.31 tok/s, 1.895x plain decoding, for Qwen3.8-27B at temperature 0.7. That run had
  this defect and measured greedy text. Speeds in the README are not affected.

### Upgrade

```bash
python -m pip install --upgrade hipengine==0.12.1
```

## v0.12.0 - 2026-12-24

This release was tested on Radeon 8060S (`gfx1151`) only. Radeon Pro W7900 and
RX 7900 XTX (`gfx1100`) were not retested.

### Highlights

- **DFlash2 for Qwen3.8-27B.** `hipengine serve` can run the DFlash2 drafter
  with the `Q4_K_M` GGUF on Radeon 8060S. Once enabled it serves ordinary requests,
  including sampling, thinking budgets, stops, logprobs, JSON mode and tool
  calls, and reuses the prompt of a continued conversation. It handles one
  request at a time; other requests join the normal batch. In our tests it was
  faster than MTP except on Japanese, and used about 10 GiB more memory. See the
  [model page](docs/model-cards/MODEL-QWEN3.8-27B.md#dflash2-speculative-decoding).
- **Recovery from Radeon 8060S stalls.** The GPU could stop responding under
  sustained serving. hipEngine now restarts its stuck compute queues
  automatically. No setting or extra permission is needed.
- **Correct text when requests overlap.** Running plain and MTP requests
  together could mix or garble their text, or fail with HTTP 500. Each group now
  keeps its own state.

### API changes

Check these before upgrading a client:

- Conflicting or unsupported speculation options now return 400 instead of being
  changed or ignored. This covers opposite values for `speculative` and
  `speculative_mtp`, unknown keys, a fractional `candidate_budget`, and sampling
  controls the model's MTP cannot apply. `"speculative": false` turns MTP off.
- A thinking limit or `min_answer_tokens` named in a request is always enforced, or
  refused with 400. To treat a limit as a hint, send
  `"speculative_mtp": {"enabled": true, "thinking": "hint"}`.
- Errors now say whether to retry, with `x-should-retry` and, for retryable 429
  and 503 responses, `Retry-After`. Two cases that were `engine_unavailable`
  have their own codes: `engine_closed` and `speculation_unavailable`. Neither
  is retryable. See the [error table](docs/API.md#error-taxonomy).
- `thinking_controls` can also be `not_applicable`.
- Import `ServerConfig`, `create_app` and `render_chat_prompt` from
  `hipengine.server`. `render_chat_prompt` is no longer in
  `hipengine.server.api`; other server modules are internal.

### Speed

- On Radeon 8060S, Qwen3.8-27B MTP drafts two more tokens when the first three
  look right. English prose can be slightly slower. Set
  `--speculative-candidate-budget` to fix the depth.

  | Qwen3.8-27B `Q4_K_M`, Radeon 8060S | Previous | v0.12.0 |
  | --- | ---: | ---: |
  | Plain | 12.1 tok/s | 12.2 tok/s |
  | MTP | 27.5 tok/s | 29.4 tok/s |
  | DFlash2 | — | 32.4 tok/s |

- On Radeon 8060S, adding a short message to a long Qwen3.8-27B conversation is
  much faster.

### Fixes

- `session.id` works with streamed chat.
- Image requests wait for running text requests to finish. Previously an image
  sent just after startup could close the engine.
- Queued work that times out or is cancelled no longer runs later.
- After an MTP failure the server keeps other requests running, and turns MTP off
  only after three failures in a row.
- JSON answers with a `name` field are no longer mistaken for tool calls.
  Required tool calls work with thinking hints.
- `usage.reasoning_tokens` matches the engine's count.

### Known issues

- Gemma 4 can produce slightly different results when requests are batched.
- MTP and DFlash2 can pick a different token from normal decoding when two
  tokens score almost the same.

### Upgrade

```bash
python -m pip install --upgrade hipengine==0.12.0
```

## v0.11.0 - 2026-12-22

### Highlights

- **Inference optimization.** The kernel audit led to changes across attention,
  matrix multiplication, expert routing and token sampling. These include
  short-prompt flash attention for Qwen, sparse attention for NemoChonk and
  GPU enforcement of output grammars during sampling.
- **Prompt and reasoning correctness.** The audit found cases where the server
  missed a reasoning block opened by the chat template or started forcing JSON
  before reasoning ended. The server now tracks each model's reasoning markers
  and applies the same effort settings when formatting prompts and generating
  answers.

### Reasoning and tool calls

- The server maps `reasoning_effort` to the loaded model's supported levels.
  Check `GET /v1/hipengine/capabilities` for the available levels, default and
  whether reasoning can be disabled. Responses report reasoning token usage.
- `--speculative-mtp-thinking auto` enforces thinking budgets when the draft
  verifier supports them. Otherwise, greedy speculative decoding treats the
  budget as a prompt hint. Use `hard` when the limit must be enforced.
- Hy4 Flash supports grammar-constrained tool calls, JSON schemas, regex and
  choice output with reasoning on or off. The server also parses Gemma 4 native
  tool calls and constrains Inkling 2 JSON, choices and tools.
- Muse Glimmer 1.5 uses its embedded chat template and resizes images to the
  model's patch grid. It rejects requests to disable reasoning.

### Prefix caching and inference

- Qwen3.8-27B can reuse a prefix even when a logprobs or structured-output
  request cached it first. Fixed differences in log probabilities between
  cache hits and misses on Qwen3.8-27B and Qwen3.6-35B.
- On Radeon 8060S, Qwen3.8-27B no longer uses a slow prefill kernel for long
  prompts with logprobs, sampling or structured output. Radeon Pro W7900 and
  RX 7900 XTX keep their existing kernels.
- Under memory pressure, the paged cache can release just the end of a long
  prefix. Flash-Next can park idle checkpoints in host memory and preferentially
  retain prefixes shared across requests.
- Qwen GGUF uses flash attention for eligible short prompts and can batch
  prompt processing with ongoing generation. NemoChonk adds new sparse
  attention and expert kernels.

### Serving and evaluation

- `--kv-storage` now defaults to `auto`. Dense models still use BF16 by
  default. Omit an explicit `bf16` setting for Hy4, which uses FP32 latent KV.
- `--ready-file PATH` signals server readiness. Generation requests wait for
  background startup checks to finish so they never share a batch with them.
- `POST /v1/hipengine/eval` scores supplied tokens with the running model and
  reports negative log likelihood, perplexity and top-1 agreement.

### Upgrade

```bash
python -m pip install --upgrade hipengine==0.11.0
```

## v0.10.1 - 2026-12-21

### Highlights

- **Radeon 8060S:** [NemoChonk Nano 95B-A7B](docs/model-cards/MODEL-NEMOCHONK.md) is much faster on Strix Halo. On the 512-input/129-output release workload, prompt processing rose from 897.2 to 1378.3 tok/s (+53.6%) and text generation from 27.8 to 44.6 tok/s (+60.6%). On the 24-token benchmark, 4096/16384-token prefill reached 2378.4/2363.9 tok/s and adaptive MTP reached 61.9 tok/s (v0.10.0: 32.9). The production quality gate passed with ΔNLL +0.00393 nats/token and 16/16 retrieval. [Release results](benchmarks/results/2026-12-21-nemochonk-gfx1151-release.json) · [Prefill/MTP bench](benchmarks/results/2026-12-21-nemochonk-gfx1151-bench.json) · [Quality gate](benchmarks/results/2026-12-21-nemochonk-quality-gate-v0101.json)
- **Strix Halo:** split sparse decode is enabled for Qwen4, and IQ4_XS grouped gate/up prefill is enabled for Qwen3.6 and Ornith.

### Upgrade

```bash
python -m pip install --upgrade hipengine==0.10.1
```

### NemoChonk changes

- Load-time Q4/Q5/Q6 G32 dense trunk packing, Q8 G32 router gate, exact Q5 G32 target screen, and Q4 MTP draft head.
- Sorted MXFP4 panel MoE prefill, panel index scoring and radix top-k, pre-decoded FP8 KV WMMA attention, and 16K single-request prefill chunks.
- Lossless suffix lookup drafting and faster MTP verification. MTP remains opt-in for serving; benchmark MTP arms matched AR token IDs.
- The wide-residual vectorization was reverted because its reduction order changed RMSNorm results; the production quality gate passed on the final tree.

## v0.10.0 - 2026-12-20

### Models and serving

- [NemoChonk Nano 95B-A7B](docs/API.md#nemochonk-on-strix-halo) runs on
  Strix Halo from the original safetensors. Text chat supports reasoning,
  streamed tool calls and structured output. Image requests load Pixtral on
  demand and accept inline PNGs without streaming or tools.
- NemoChonk can serve up to eight requests. Its built-in draft head is opt-in:
  mixed batches can be slower than ordinary decoding. Use ordinary decoding
  for grammar constraints, JSON close forcing and logprobs.
- [Muse Glimmer 1.5](docs/API.md#muse-glimmer-15) adds a new tokenizer,
  vision projector and DFlash2 draft format. Use matching 1.5 files with
  `--speculative-provider dflash`. For text, you can also load the packed
  INT4 checkpoint and its matching assistant without converting them to GGUF.
  Image input requires the GGUF target and projector.

### Performance and fixes

- NemoChonk waits for complete UTF-8 characters before streaming text. A
  character split across tokens could previously interrupt generation.
- On Strix Halo, Qwen3.6-35B-A3B ParoQuant W4 shares inputs across expert
  projections and reuses GPU commands for longer greedy requests. Its
  multi-token prediction (MTP) verifier writes recurrent state in groups.
  [PARO MTP](docs/MTP-SERVING.md) defaults to two draft candidates when enabled.
- Strix Halo also reuses GPU commands for eligible Ornith, Qwen4 and Muse Glimmer
  requests. Flash-Next instead issues single-request decode operations directly.
- DFlash now honors a fixed candidate count even outside the adaptive
  range. Invalid fixed counts raise an error.
- Single-request prefill now uses smaller chunks for dense Qwen3.8-27B to
  fix a slowdown, and larger chunks for Qwen3.6-35B-A3B, Gemma 4 26B-A4B and
  NemoChonk. See the [Radeon 8060S measurements](benchmarks/README.md#strix-halo-release-measurements).
- Qwen4 combines verification operations on W7900 and accounts for each
  grid barrier when reserving temporary GPU memory.

## v0.9.1 - 2026-12-18

### Highlights

- **Radeon Pro W7900:** Qwen4-35B-A3B processes prompts and generates text
  faster with ordinary decoding and NextN multi-token prediction.
- **Strix Halo:** Ornith 1.5 35B-A3B processes prompts faster with native HIP.
  No additional compiler is required.
- **Optional tools:** serve Qwen4 with a DFlash2 draft model or install
  the `loom` extra for supported GPU kernels.

### Upgrade

```bash
python -m pip install --upgrade hipengine==0.9.1
```

For the optional Loom compiler on Linux x86-64 with Python 3.12 or newer,
install `python -m pip install 'hipengine[loom]==0.9.1'` instead. hipEngine
looks for the compiler in the serving environment. Without it, supported
models continue to use native HIP kernels.

### Qwen4 on W7900

- Single-request generation reuses GPU commands across tokens. Separate
  attention paths handle dense and sparse layers, and NextN reuses the
  commands that check proposed tokens. Prompt processing also batches
  embedding lookups and reuses converted inputs across routed experts.
- [DFlash2 serving](docs/LOOM.md#serve-qwen4-with-dflash2) uses a separate
  BF16 or Q8_0 GGUF draft model, not the NextN head. Select
  `qwen4_exp_dflash2`, serve one active request and send
  `"speculative_mtp": true`. Check `hipengine.speculative_mtp.used` in the
  response. The target uses the exact Q5_K correction during verification.
- NextN was the fastest hipEngine option in the [W7900 comparison](worklog/entries/20261218T012152.090311Z-lhl-qwen4-w7900-19dc60.md).
  All three modes passed retrieval but solved one fewer code task than
  `strict`. The comparison used development builds, not a rerun of the two
  release tags.

### Strix Halo prompt processing

Eligible single-request mixture-of-experts prompts now reuse weights across
rows in full 256-row chunks. The raw Q5_K projection uses BF16 matrix
operations without separate conversion buffers. Partial chunks and `strict`
keep their previous paths. See the [Ornith implementation notes](docs/LOOM.md)
and [quality checks](benchmarks/results/2026-12-17-gfx1151-ornith-q5-wmma-quality.json).

[All changes since v0.9.0](https://github.com/shisa-ai/hipEngine/compare/v0.9.0...v0.9.1)

## v0.9.0 - 2026-12-18

### Highlights

- **Five more model families:** Qwen4-35B-A3B, Hy4 Flash, Inkling 2 Mini,
  Muse Glimmer 30B and dense Llama safetensors.
- **Image input:** use a matching vision projector with Gemma 4 or Muse Glimmer.
- **Faster AMD inference:** Qwen4 and Inkling ship optimized defaults for
  Radeon Pro W7900 and Radeon 8060S. Hy4 keeps its large lookup table on SSD.
- **More ways to draft tokens:** adaptive Qwen4 multi-token prediction (MTP),
  Muse Glimmer DFlash, Inkling DSpark and Qwen feature drafters.
- **More reliable serving:** better streaming tool calls, cancellation,
  long-context cache handling and diagnostics for concurrent requests.
- **Upgrade note:** install the wheel for inference. Use a source checkout for
  research scripts. Some optimized paths produce different greedy text.

### Getting started

```bash
python -m pip install --upgrade hipengine==0.9.0
hipengine serve --model /path/to/model.gguf
```

Keep all shards of a split model together and pass the first one. Start with
ordinary generation before adding a drafter or a vision file. Check the
[model table](docs/MODELS.md) for supported formats and hardware, and
`GET /v1/hipengine/capabilities` for features of the running server.

### New models and image input

| Model | What you can run | What to know |
| --- | --- | --- |
| [Qwen4-35B-A3B](docs/model-cards/MODEL-QWEN4-35B-A3B.md) | Text and chat with `UD-Q4_K_XL` on both AMD backends | Keep the second shard for embeddings. The Q8 draft head is optional. |
| [Hy4 Flash](docs/API.md#hy4-flash-text-inference) | `Q4_K_M` text generation on Radeon 8060S | Engram lookups read the GGUF on demand. Expert weights still need GPU-accessible memory. |
| [Inkling 2 Mini](docs/model-cards/MODEL-INKLING2-MINI.md) | Packed GGUF text generation and streaming on both AMD backends | The GGUF text path is separate from the original-checkpoint vision implementation. |
| [Muse Glimmer 30B](docs/API.md#muse-glimmer-prefix-reuse) | Text, ATEM chat and tool parsing, and image input on Radeon 8060S | A single resident cache reuses the common prefix up to the first image. |
| [Dense Llama](docs/MODELS.md#dense-llama-checkpoints) | Compatible `LlamaForCausalLM` safetensors on both AMD backends | The loader expands supported FP8 files to BF16 in memory. This is not a general Llama GGUF loader. |

- **Gemma 4** accepts images through Python and the server with a separate
  `mmproj` file. [Image setup](docs/reference/GEMMA4-VISION.md) covers the
  W7900 checks. Audio input is not implemented.
- **Surya OCR 2** now runs its vision encoder and text decoder on W7900 as
  well as Radeon 8060S. See the [OCR guide](docs/model-cards/MODEL-SURYA.md).

### Faster prompt processing and generation

- **Qwen4** uses wider attention and projection operations for eligible prompt
  chunks on both GPUs. The general dense projection stays in FP32 because
  reducing its precision failed a mixed Japanese/English quality check.
- **Hy4 Flash** uses GPU matrix instructions for prompt attention while keeping
  the latent cache in FP32. Sparse decode selects keys on the device. The
  [long-prompt results](benchmarks/results/2026-12-16-gfx1151-hy4-long-prefill.json)
  include sustained generation through 8,192 output tokens.
- **Inkling 2 Mini** keeps packed expert weights and routing on the device and
  replays GPU work across decode steps. The [W7900 comparison](benchmarks/results/2026-12-14-w7900-inkling2-long-decode.json)
  separates time to first text from generation speed through 32K prompts.
- **Qwen-family GGUF** reuses Q4 and Q5 weights across more prompt rows and
  starts replaying single-request decode graphs earlier on Strix Halo.
  Ornith 1.5 35B-A3B was among the workloads checked.
- **Muse Glimmer** batches prompt attention and replays decode and verification
  work on the GPU. Repeated requests can skip a shared prefix.

For recorded rates and their workloads, see [performance highlights](README.md#performance-highlights)
and the [benchmark report](benchmarks/README.md). These results come from
existing runs on the named hardware, not a new benchmark of the release tag.

### Speculative decoding

A drafter proposes tokens and the target checks them. The extra work can cost
more than it saves. Compare with ordinary generation on your own prompts.

- **Qwen4:** the W7900 path adapts draft depth and batches verification.
  [W7900 results](worklog/entries/20261217T125006.234054Z-lhl-qwen4-w7900-5fd09d.md)
  and [8060S results](benchmarks/results/2026-12-12-gfx1151-qwen4-35b-mtp-economics.json)
  differ in both hardware and outcome. Do not assume identical text across
  the optimized and ordinary paths.
- **Muse Glimmer:** opt into DFlash with a matching draft GGUF, BF16 cache and
  one greedy request. Both buffered and streamed replies are supported.
- **Inkling:** DSpark verifies candidates against the target and restores
  rejected state. Use non-streaming requests for the GGUF drafter.
- **Qwen3.5 GGUF:** DSpine and EAGLE-4 use intermediate target activations
  with compatible `Q4_K_M` models on Radeon 8060S.
- **ParoQuant:** bounded MTP chains and the shared adapter now cover gfx1151.
  The runtime honors the checkpoint's special tokens and request stop IDs.

See [MTP serving and separate drafts](docs/MTP-SERVING.md) before choosing
between `speculative_mtp` and `speculative`. They are not interchangeable.

### Serving, cache management and fixes

- **Tools and reasoning:** streaming and final XML parsing agree on tool-call
  boundaries. Named tool requests can force a function header without forcing
  parameter values. Multiple tool results keep separate response blocks.
  Qwen4 preserves tool and reasoning delimiters during generation.
- **Cancellation and recovery:** cancellation details survive partial streams.
  Failed batches release speculative state and can replay unaffected prompts
  that have not started. A failed native launch stops direct replay.
- **Long contexts:** Qwen3.5/3.6 MoE GGUF supports explicit INT8 cache storage.
  Compatible dense INT8 layouts support batched MTP. Compact DMS supports
  single-request NextN verification with rollback, not packed DMS requests.
- **Readiness:** `GET /ready` distinguishes requested compact storage from
  the prepared policy and observed stores. A successful readiness check does
  not establish that a full-length request fits. See [DMS serving](docs/reference/DMS-SERVING.md).
- **Correctness:** fixes cover partial-page attention, Gemma sliding-cache
  checkpoints, short-prompt dispatch, stale Inkling cache entries, sampling
  ties and reuse of GPU buffers across requests.
- **Resource lifetime:** release Muse Glimmer weights and graph resources on
  close, retire scratch buffers with their sessions and protect in-flight
  transfers from staging-buffer reuse.

### Packaging and validation

- Installation selects `tokenizers` below 1.0. Version 1.0 removed interfaces
  used to reconstruct tokenizers and decode streamed tokens. Use a separate
  environment if another application requires 1.0.
- Developers can [compile and launch Loom kernels](docs/LOOM.md) on HIP
  streams. Native HIP remains the default and does not require Loom.
- The wheel ships `hipengine` without the repository's research `scripts`
  package. Run benchmark and developer commands from a checkout. The CLI
  and Python inference API remain in the wheel.
- Production arithmetic can change token choices near a tie. The
  [quality checks](docs/EXECUTION-PROFILES.md) compare reference operations,
  gold-text likelihood, retrieval and task results. Repeated runs of the same
  schedule still have to agree. Strict and explicitly exact comparisons keep
  their identity requirements.
- The [optimization guide](docs/OPTIMIZATION.md) now asks contributors to
  check that small benchmarks rank candidates the same way as real requests
  before relying on them to discard alternatives.

[All changes since v0.8.3](https://github.com/shisa-ai/hipEngine/compare/v0.8.3...v0.9.0)

## v0.8.3 - 2026-10-23

Patch release fixing GPU resource cleanup and Gemma 4 serving, correcting
Flash-Next Q4 decode selection, and reducing redundant Flash-Next prefill
and speculative decode work. APIs remain alpha; support depends on the
model, backend, storage layout, and request shape.

### Fixed

- **Gemma 4 INT8 KV on Strix Halo.** Register the direct INT8 attention
  consumers for gfx1151 so public generation can select them.
- **Gemma 4 serving memory.** Layers share temporary workspaces instead of
  allocating a full set per layer, preventing first-decode out-of-memory
  failures on a default W7900 server.
- **GPU resource cleanup.** `LLM.close()` releases the generator and its MTP
  head. Gemma attention scratch no longer synchronizes streams owned and
  already destroyed by a decode-graph session.
- **Flash-Next on gfx1100.** The GDN DPP library builds for the selected or
  detected GPU architecture rather than hard-coding gfx1151.
- **Flash-Next Q4 decode.** Production uses the registered strict Q4
  implementation after an isolated numerical failure in the DP4A variant.
  Other production implementations remain enabled.
- **Flash-Next prefix eviction.** Cached snapshots are removed by owner
  identity rather than array-valued equality.
- **Packed INT8 MTP.** Verification rows from the same request can share
  that request's KV blocks, avoiding an unintended AR fallback.
- **Gemma MTP opt-out reporting.** Requests with `speculative_mtp=False`
  report the ordinary decode route.

### Changed

- **Flash-Next prefill and decode work.** Prompt-cache construction batches
  predictor work and omits unused projections and outputs. Idle prefill uses
  admitted capacity; shared-batch attention avoids redundant selection
  transfers; attention position and partial-restore cursor uploads are reused
  or combined.
- **Flash-Next MTP proposals.** A request-local vocabulary subset reduces
  draft-head work, with a full-head fallback. Greedy requests can also propose
  repeated sequences from their own prompt/history. Target verification still
  decides which tokens are committed; sampled requests do not use prompt lookup.
- Benchmark helpers check prepared-request token counts and distinguish
  per-request decode rates from whole-cohort throughput.

### Known Limitations

- The Flash-Next Q4 repair does not establish full-model numerical parity;
  broader numerical and task-quality validation remains open.
- This release does not change the existing model/backend capability limits.

## v0.8.2 - 2026-10-22

Patch release that roughly doubles usable GGUF context on 24 GB GPUs, sizes
compact DMS for the rows it keeps, and adds prefix reuse and prefill time
sharing to Qwen3.8 Flash-Next serving. APIs remain alpha; support depends on
the model, backend, storage layout, and request shape.

### Changed

- **More context on 24 GB GPUs.** Qwen3.8-27B Q4_K_M single-request automatic
  context on an RX 7900 XTX:

  | KV configuration | v0.8.1 | v0.8.2 |
  | --- | ---: | ---: |
  | BF16 KV, MTP on | 28,160 | 61,440 |
  | BF16 KV, MTP off | 55,808 | 83,456 |
  | INT8 KV, MTP on | 17,664 | 71,680 |
  | INT8 KV, MTP off | 46,336 | 98,304 |
  | DMS INT8, MTP on | 110,592 | 262,144 |

  Each context served a prompt at about 97% depth. With automatic request
  slots, a BF16 + MTP server now picks two slots at 35,072 tokens; pass
  `--max-active-requests 1` for the long single-request context. The savings
  come from:
  - INT8 prefill staying on the layer-outer route, with one-plane resumable
    checkpoints and none at one request slot.
  - The eight-request Q5 MMQ sidecar (about 1 GiB) loading only when the
    server can reach eight requests.
  - The shared Q4_K token table mapped from host memory
    (`HIPENGINE_GGUF_HOST_TOKEN_EMBEDDING=0` keeps it on the device).
  - The MTP draft's hot-vocabulary cache (0.5 GiB) given back to context
    when the context would otherwise fall short of the model maximum. Decode
    is about 2% slower without it; the startup log names the choice, and an
    explicit `HIPENGINE_GGUF_MTP_HOT_VOCAB` is always kept.
- **Compact DMS sized for retained rows.** Exact-budget DMS sizes its store
  for the rows the policy keeps at the served context. `max_tokens` is
  clamped to the store left after the retained prompt, a clamped reply ends
  with `finish_reason: "length"`, and the startup banner prints the output
  limit. See [DMS sidecars](docs/API.md#run).
- **Flash-Next prefix reuse.** With the default `--prefix-cache radix`,
  Flash-Next restores KV, recurrent, and MTP draft state from device
  checkpoints and prefills only the new suffix. On gfx1151, a follow-up to a
  24.8K-token prompt reached its first token in 0.68 s instead of 59.4 s.
- **Flash-Next prefill time sharing.** While decode is due, long prefills run
  in bounded chunks and yield at completed-layer boundaries, which lowers
  decode inter-token tail latency for peers of a long prompt.

### Fixed

- A two-slot GGUF server no longer refuses a near-full-context prompt because
  the KV pool charged the packed verification state twice.
- DMS startup banners name the resolved context instead of "unknown", and
  capacity warnings suggest INT8 KV only to servers not already using it.
- Streamed Flash-Next replies report `cached_tokens` and prefix-cache
  diagnostics.
- The strict Q4 route rebuilds the Q8_0 down-projection tile map instead of
  passing an invalid row total to the guarded Q8_0 owner.

### Known Limitations

- Compact-DMS serving remains single-request. Automatic context choices
  include a safety margin and are not measured maximum-capacity boundaries.
- Shared MTP and AR target execution for Flash-Next is opt-in
  (`HIPENGINE_QWEN4_EXP_SHARED_MTP_TARGET=1`) because it measures slower than
  separate execution. Other limitations from v0.8.1 remain unchanged.

## v0.8.1 - 2026-10-21

Patch release fixing GGUF serving startup and memory sizing on small GPUs,
and reducing compact-DMS prefill and speculative rollback overhead. APIs
remain alpha; support depends on the model, backend, storage layout, and
request shape.

### Fixed

- **GGUF serving on 24 GB GPUs.** Automatic context sizing now accounts for
  prefill scratch, resumable INT8 checkpoints, prefix snapshots, MTP draft
  and verification state, and shared KV-pool reserves. Dense GGUF chooses
  fewer resident request slots when needed to preserve usable context;
  explicit context and request-slot settings remain available.
- **Compact DMS with MTP.** Completed compact layers and portable NextN
  prefix KV snapshots use host staging to avoid overlapping full device
  allocations. MTP normalization uses bounded chunks, and bulk prefill
  storage is released before compact-layer restoration and verifier setup.
  See the [24 GB context table](README.md#long-context-on-a-24-gb-gpu) for
  automatic sizing and the confirmed serving window.
- **DMS sidecars in Hugging Face snapshots.** Symlinked `dms_metadata.json`
  files now resolve companion files beside the snapshot metadata rather
  than looking only in the cache's `blobs` directory.
- **Startup failure reporting.** A warmup that closes the engine now fails
  startup instead of leaving the server marked ready. Pinned-context
  warnings report the requested size and the estimated memory fit correctly.
- **ROCm virtual-memory compatibility.** Shared KV backing recovers from
  rejected sub-range access updates and clears handled HIP errors before
  continuing.
- **Speculative rollback lifetime.** DMS keeps its undo image until the
  enclosing transaction finishes. Failed cleanup remains retryable and
  restores recurrent state as well as KV.

### Changed

- **Lower DMS overhead.** Exact-budget prefill collects and packs each layer
  in one model pass. Speculative cycles use a bounded append-tail journal
  when no token can expire, with the full transaction as fallback. Retention
  decisions, INT8 codec arithmetic, FP32 scales, and MTP policy are unchanged.
  Measurements, state comparisons, and limits are in the
  [benchmark report](benchmarks/README.md#16k-int8mtp-with-and-without-dms--rx-7900-xtx).
- NextN providers share the draft weights and reserve prefill scratch for
  the rows they execute rather than the target's full context.

### Known Limitations

- Compact-DMS serving remains single-request; packed DMS ownership is not
  implemented. Automatic context choices include a safety margin and are
  not measured maximum-capacity boundaries.
- The long-context confirmation exercises serving and memory ownership,
  not a new long-context task-quality evaluation. Other model-specific
  limitations from v0.8.0 remain unchanged.

## v0.8.0 - 2026-10-19

Adds Gemma 4 text inference and speculative decoding, makes shared-batch
Qwen3.8 Flash-Next serving the default, and repairs request isolation,
streaming, and GPU kernel paths. APIs remain alpha; support depends on the
model, backend, storage layout, and request shape.

### Added

- **Gemma 4 26B-A4B text inference.** GGUF models run through `LLM.generate()`
  and `hipengine serve` on gfx1100 and gfx1151, with the embedded chat template,
  separate reasoning content, greedy or sampled generation, and BF16 KV.
  An external assistant head supplies multi-token prediction (MTP), including
  sampled requests and resident batching of up to four requests. See
  [Gemma 4 usage](docs/model-cards/MODEL-GEMMA4.md) and the
  [assistant-head reference](docs/reference/GEMMA4-ASSISTANT-MTP.md).
- **Decode-path visibility.** `GET /v1/hipengine/decode` reports the physical
  decode batch and lifecycle counters. Capabilities expose the active route,
  and completed Flash-Next responses report their own decode-width histogram
  rather than treating HTTP queue width as device concurrency.

### Changed

- **Flash-Next uses shared-batch serving by default.** Concurrent requests share
  a paged KV block pool and a decode batch, with eight active requests by
  default. Prompt chunks rotate across prefilling requests while active
  generation continues, so a short arrival does not wait for a long prompt's
  entire prefill. See [Flash-Next concurrency](docs/API.md#flash-next-concurrency).
- **Flash-Next discovers its MTP head beside the target.** The server searches
  neighbouring model directories for a compatible head; `--draft-model` pins
  one explicitly. Automatic MTP runs a lone compatible greedy or
  processed-argmax request and returns it to the shared batch when another
  request arrives. Explicit `speculative_mtp: true` keeps MTP selected;
  sampled Flash-Next requests require that explicit selection.
- **Model-specific execution updates.** Flash-Next prefill and decode use the
  revised production kernel paths, and shared batch decode can replay graph
  segments. Gemma 4 gains grouped expert prefill and revised attention and
  verification paths. YuE2 executes both classifier-free guidance branches
  together and splits decode attention across the KV range. Measurements and
  comparison scope are in [the benchmark report](benchmarks/README.md),
  including the refreshed Flash-Next gfx1151 topline.

### Fixed

- Concurrent MTP request failures no longer kill the resident engine. Request
  state, cancellation, failed-step recovery, and speculative rollback retain
  their own ownership across batching.
- Flash-Next streaming preserves UTF-8 and generated whitespace, filters stop
  strings before publication, reports committed MTP events and logprobs, and
  keeps chat-template markers out of visible text. Multimodal answers follow
  the text response contract. Buffered SSE flushing is no longer reported as
  model decode throughput.
- Resident preparation refusals return structured HTTP 503 errors with the
  actual capacity or configuration remedy. Stop diagnostics identify one
  cause and the matched stop string.
- GPU fixes cover overlapping DMS append compaction, a shared-memory race in
  segmented GDN prefill, and Q4/Q5 packed-layout collisions introduced during
  integration. Gemma 4 strict execution no longer selects the production-only
  wide-thread expert path.

### Known Limitations

- Gemma 4 support is text-only and uses BF16 KV; image/audio input and tool-call
  parsing are not implemented. See the server API and assistant-head reference
  for request-control support.
- Flash-Next explicit MTP runs on a per-request staging runner, not in the
  shared autoregressive decode batch. A request beyond the batch slot's
  65,536-position bound also decodes on its staging runner. Neither default
  slot count nor batch capacity establishes a new long-context quality claim.
- Generic draft-model HTTP providers remain disabled until they implement
  bounded service-owned submission. This does not disable the model-owned
  Gemma, Qwen, or Flash-Next MTP routes.
- APIs and supported combinations may change before 1.0.

## v0.7.1 - 2026-10-14

Patch release fixing long-song YuE2 generation and the default song-generation
context budget. APIs remain alpha; support depends on the model, backend, storage
layout, and request shape.

### Fixed

- **YuE2 default song budget.** The resident AR context is now sized to fit the
  shipped default semantic generation budget. Requests are checked against both
  the runtime allocation and the checkpoint context limit before prefill, so an
  oversized request fails with a named request error instead of reaching a
  runtime position check.
- **YuE2 long-song NAR attention.** Tiled non-autoregressive (NAR) attention now
  preserves the complete key sequence for every query tile. Long songs no longer
  lose NAR context after roughly 82 seconds and develop the associated audio
  corruption. Scalar and tensor-core attention paths share the corrected key-count
  contract and have regression coverage.
- **DMS resident session sizing.** The DMS resident runner now accepts the same
  explicit context-size keyword as the shared GGUF runner, keeping compact DMS
  session reservation compatible with the context-sizing path.

## v0.7.0 - 2026-10-06

Adds YuE2 song generation, extends speculative decoding controls, and improves
shared-context growth and memory admission. APIs remain alpha; support depends
on the model, backend, storage layout, and request shape.

### Added

- **YuE2 song generation.** A native, torch-free pipeline is available through
  `LLM.generate_song()` and `POST /v1/audio/songs`. Lyrics and a style prompt
  produce 48 kHz stereo WAV or JSON provenance. The companion decoder checkpoint
  can be selected with `--vae-model`; see
  [the YuE2 model card](docs/model-cards/MODEL-YUE2.md).
- **More speculative decoding controls.** Supported multi-token prediction (MTP)
  routes now serve log probabilities, forced-token queues, text-keyed constraints,
  and sampled thinking budgets. Thinking policy is retained across batching and
  streaming.
- **Public compact BF16 DMS serving.** The compact retention path described in
  [the DMS reference](docs/reference/DMS.md) is exposed through single-request
  serving.
- **Elastic shared GGUF KV backing.** HIP virtual memory reserves stable device
  addresses while physical key/value (KV) storage grows on demand. Prefix
  snapshots remain reusable across stable-arena growth.

### Changed

- **Parallel tool calls are enabled by default.** XML tool-call streaming and
  constrained MTP prefill have also been repaired.
- **Resident-memory admission prices allocation before it happens.** KV arenas,
  packed workspace leases, and speculative buffers share named budget charges.
  Virtual-memory admission includes per-plane allocation-granularity padding,
  both initially and before growth. Eager packed workspace allocation is bounded.
- **Model-specific kernel improvements.** Selected Strix Halo GGUF routes use
  revised dense-IQ dispatch, Q5 decode schedules, fused gate/up operations, and
  residual-add fusion. YuE2 uses paired output-head execution, vocabulary-window
  sampling, and tensor-core attention. Performance evidence and hardware scope
  remain in [the benchmark rollup](benchmarks/README.md); these changes do not
  imply a uniform speedup across models or hardware.

### Fixed

- Declared serving contexts are respected when sizing resident sessions.
  Allocation retries remain positive and block-aligned, and stop at the smallest
  valid context instead of retrying zero or negative lengths.
- Pool growth and cleanup preserve allocation ownership. Failed releases remain
  charged until physical handles are released, and packed workspaces close before
  their KV pool. Prefix reuse, cancellation, reclaim, and refill have additional
  regression coverage.
- INT8 routes bind the declared scale dtype and choose automatic MTP width from
  the storage capability. Compatible layouts support packed multi-choice MTP
  beyond a 1,024-token live context.
- DMS compaction separates read and write phases, and transaction journals
  restore allocator ownership and model state on speculative rollback.
- Temporary host arrays remain alive through asynchronous uploads.
- A long-context INT8 KV server no longer returns HTTP 500 on a request that
  follows a concurrent autoregressive/speculative pair, and multi-choice no
  longer fails on such a server. The direct INT8 batch leaf reads retained INT8
  planes on every full-attention layer it covers, but a long-context INT8
  session keeps a BF16 prefix of those layers for quality, so those layers have
  no retained planes and take the standard batch leaf instead. One packed batch
  cannot run both leaves, and the session was still advertising the declared
  width, so it built a batch that the packed decode then rejected. Such a
  session now caps the packed width at one row and serializes; results are
  unchanged and stay exact against the autoregressive baseline.
- `/ready` reports the effective width as
  `model.kv_capability.max_packed_rows`, which previously differed silently from
  the declared `max_direct_rows`.

### Known Limitations

- Song generation serves one request at a time, takes minutes rather than
  seconds, and returns only the finished song; there is no streaming form. A
  concurrent request receives retryable HTTP 429 `engine_busy`. The companion
  decoder checkpoint is required.
- Compact BF16 DMS public serving is single-request; broader concurrency and
  retention-quality claims are not established by exposing this route.
- APIs and supported combinations may change before 1.0.
- INT8 speculative decoding's supported scope is dense GGUF with a NextN head,
  uniform paged per-token/head INT8 K/V with `fp32` per-token-head scales, and
  registered gfx11 kernels. Inside that scope, packed verification runs at
  group widths up to the artifact's admitted no-mirror capability (physical c4),
  and sampled requests, `n>1` multi-choice in one request, and concurrent
  requests coalesced into one decode step all speculate and match the
  autoregressive ids.
- Compact DMS is a retention topology on top of INT8, not another name for it.
  DMS plus INT8 MTP runs the same row-bulk verifier with the DMS store journal
  for eviction and compaction, and reproduces the DMS plus INT8 autoregressive
  ids and finish reason. The packed decode graph is BF16-only, so a DMS INT8 row
  verifies through the serial-exact route with `allow_graph=False`.
- The route a speculative request actually took is reported one level below the
  top-level metadata: `choices[0].hipengine.diagnostics.specdec2_mtp2` carries
  `plan_reason`, `plan_ar_only`, `provider_readiness`, `provider_decline_reason`,
  `cycles`, and `failure_reason_counts`. An explicit `speculative_mtp: true`
  request that cannot use the speculative route is not silently downgraded -- it
  either runs MTP or reports why it did not -- but a client reading only the
  top-level block sees zero cycles and no reason.
- A structured request (`response_format: {"type": "json_object"}`) declines the
  speculative provider on INT8 KV and decodes autoregressively with that reason
  reported. The JSON-object close-forcing processor also raises one recoverable
  `precommit_failure_ar_fallback` ("no finite logits remain after token
  constraints") that the fallback absorbs; the response is still valid JSON.
- INT8 speculative decoding still does not establish INT8-versus-BF16 output
  quality, and the INT8 storage policy's own resident-context figures do not
  transfer to the BF16 default.

## v0.6.1 - 2026-09-22

Fixes long-prompt prefix reuse, widens speculative decoding on INT8 KV, and adds
measurement to the terminal chat client. Prefix reuse now works on prompts long
enough that a reply crosses a cache boundary — the case where it previously
reused nothing and re-prefilled the entire prompt on the non-speculative route.
Speculative decoding on INT8 KV now covers sampled requests and multi-request
groups, and the autoregressive finish rule applies to a whole verified chain, so
`min_tokens`, EOS and stop ids, and stop sequences are servable on the
speculative routes. Hardware validation covers Radeon RDNA 3 (`gfx1100`: RX 7900
XTX, Pro W7900) and Strix Halo (`gfx1151`: Ryzen AI MAX+ 395 with Radeon 8060S);
support and results are specific to each model and backend. Numbers live in
[`benchmarks/README.md`](benchmarks/README.md) and the dated performance history
in [`benchmarks/CHANGELOG.md`](benchmarks/CHANGELOG.md).

### Added

- **`/bench` in the terminal chat client.** `hipengine chat` gains `/bench [in]
  [out]` (default 512 in, 32 out), which sends one cold and one repeat request
  per route of the running server and prints one column per metric:
  `mtp | cache | prefill tok/s | prompt tok/s | decode tok/s | ttft s | tpot ms`.
  TTFT and TPOT are separate columns because they are the two sides of the trade
  speculative decoding makes against decode throughput. Each route gets its own
  nonce-prefixed prompt so one route's cold run cannot hit the other's cache
  entry, and a route the server refuses is reported as a note instead of failing
  the bench. The plain, dependency-free client prints the same table.
- **Prefix-cache accounting in responses and chat.** Chat completions now report
  the vLLM-compatible `usage.prompt_tokens_details.cached_tokens`, summed from
  the per-request prefix-cache diagnostics. It is omitted entirely when no output
  carried prefix telemetry, so the server never reports a zero it did not
  measure, while a cache that was consulted and missed reports `0`. The chat
  client's per-reply line reports `N tokens · prefill X tok/s · decode X tok/s ·
  cached N · ttft · total`, adds `prompt X tok/s` when a cache hit made the
  prefilled portion smaller than the prompt, and `/usage` gains a cumulative
  `cached` row.
- **Startup warms the width the server admits and the speculative route.** The
  scratch probe was sized from `max_active_requests or 1`, and unset means "no
  server-wide cap", so on a default server the probe asked for one row and
  skipped every packed and MTP warmup it exists to run. The probe now takes the
  width the server can actually admit, and a new `mtp_smoke` startup stage sends
  one bounded request with `speculative_mtp: true` through the production
  batcher before readiness, recording both the resolved route and the route the
  batcher realized, so a silent fallback to normal decoding is visible. A failing
  MTP warmup is recorded as `failed` and does not fail startup.
- **Sampled and multi-request speculative decoding on INT8 KV.** The packed
  target verifier binds the retained INT8 payload planes and their per-token-head
  scale metadata, so a speculative request group of more than one row speculates
  instead of falling back to normal decoding, and multi-session packed INT8
  prefill no longer collapses to one row. Requests using `temperature`,
  penalties, `logit_bias`, or `suppress_token_ids` now speculate on INT8 KV as
  well; the declarations list `greedy_fast` and `sampled` for INT8, and the
  runtime gate that requires an evidence row matching this backend,
  architecture, weight quant, and artifact size is unchanged. A group width the
  artifact does not qualify for fails with a named capability error rather than
  downgrading silently.
- **Speculative routes honour the autoregressive finish rule.** The cycle commit
  implemented one finish rule — EOS on the last visible token of a greedy chain —
  so `min_tokens`, `eos_token_id`, `stop_token_ids`, and
  `stop_token_sequences` had to stay off the speculative routes. The rule now
  applies to the whole verified chain, selects the terminal prefix, commits
  before the terminal token, retains no model state past that prefix, and reports
  `eos` or `stop` with the same `stop_token_id` / stop-sequence detail the
  autoregressive route reports. The four fields are servable.
- **An engine-neutral agentic session replay harness.**
  `scripts/agentic_session_compare.py` replays a recorded agent session against
  any OpenAI-compatible endpoint over HTTP, preserving `tool_calls`,
  `tool_call_id`, and `name` verbatim instead of flattening them to role and
  content. It requests `stream_options.include_usage` and records per-turn
  prompt tokens, first-token time, decode rate, wall time, content deltas, and
  tool-call chunks, aggregating cold and warm passes separately. `--dry-run`
  checks request fidelity offline and `--no-tools` omits the tool array.

### Changed

- **The startup scratch probe prices its width before allocating it.** The probe
  acquires one resident session per slot, each preallocating its own KV pages and
  packed workspace lease, but the capacity estimator prices one session — so a
  widened probe asked for four slots that each fitted alone and the fourth
  allocation failed after four out-of-memory attempts at startup. The probe runs
  at the configured request width, reduces to one slot when the machine cannot
  hold that width, records the numbers in `startup.checks.scratch_probe` and the
  `/ready` diagnostics, and retries at width one when a wider probe fails to
  allocate. Only a width-one failure is fatal, and a fatal eager-startup stage
  now exits non-zero instead of leaving the process listening while unready.
- **A diagnostic override runs the direct INT8 route on its declared contract.**
  Route resolution required the runtime action to be `admit`, so a documented
  `diagnostic_override` — where the engine has already answered the selection
  question — never consulted the kernels. "May this session execute mirror-free
  INT8" is now a capability question that admits the override, while "is it
  admitted to allocate" stays strict and still governs the retained BF16 mirrors.
  The registry lookup remains the capability check, so a contract no kernel
  registers still refuses.

### Fixed

- **Prefix reuse no longer loses the boundary a following turn can reach.** The
  native decode step refreshes the prefix cache after every token, so any reply
  long enough to cross the next 256-token boundary captured a boundary *past*
  that request's own prompt end, and the supersede loop evicted the
  prompt-aligned capture with it. The survivor sat deeper than any token count a
  following turn can match, so that turn matched no live prefix at all and
  re-prefilled the whole prompt. Both boundaries are now captured and retained,
  with the prompt-aligned one ranked above the decode-time one, which a resend
  cannot reach; under retained-budget pressure the decode-time entry is trimmed
  first. Measured on `qwen3.8-27b` on `hip_gfx1151` with one server command and
  the `/bench` cold-then-cached pair, before and after on the same machine:
  with speculation off, a 2048-token prompt reused 0 tokens at 8.19 s to first
  token before the fix and 1792 tokens at 1.32 s after it; 8192 reused 0 at
  32.41 s and 7680 at 1.43 s. The speculative route already reused 1792 and 7680,
  and every route that already reused keeps its depth.
- **`LLM` exposes the resident capacity estimate.** The startup probe's width
  preflight looked for `resident_capacity_estimate` on the object the server
  holds, and `LLM` delegates generator hooks through explicit methods rather
  than attribute passthrough. The lookup found nothing, so every probe ran at its
  configured width and the preflight was dead code on a real server. Unit tests
  passed because their fakes carried the method.
- **`/help` no longer drops the `/bench` arguments.** The help table passed
  command strings straight to the renderer, which read `[in]` and `[out]` as
  style tags and removed them, so `/help` showed `/bench` with no arguments while
  the plain client printed them.
- **`docs/ENVS.md` describes which commands get the 503.** The
  `HIPENGINE_ENGINE_COMMAND_TIMEOUT_SECONDS` entry claimed an exhausted command
  budget is reported as HTTP 503 `engine_unavailable`. That holds for commands
  that serve a request, and not for the readiness and metrics diagnostics, which
  swallow the exception and lose their live snapshot fields instead.

### Known Limitations

- `/ready`'s worst-case latency is the engine command timeout, which defaults to
  300 seconds, because the readiness read enqueues a command onto the single
  driver thread and waits behind whatever engine work is already running. The
  event loop stays responsive and the verdict comes from the server's own startup
  state, so this costs diagnostics rather than correctness, but no load balancer
  treats a five-minute probe response as healthy. Lower
  `HIPENGINE_ENGINE_COMMAND_TIMEOUT_SECONDS` for a tight probe. `/health` returns
  a static payload and is unaffected.
- The finish-rule and metadata set (`min_tokens`, `eos_token_id`, stop ids, stop
  sequences, and `logprobs`) is still refused on both BF16 and INT8 KV
  speculative routes; only the sampled route applies the finish rule. This is not
  a storage question and the refusal is explicit.
- The prefix cache's retained budget is still `max(1, capacity)` entries while a
  long-decoding request can now hold two, so under a saturated budget
  conversation capacity trades against decode-time reuse depth. The decode-time
  entry is trimmed first, so the effective floor is the previous behavior.
- INT8 speculative decoding does not establish INT8-versus-BF16 output quality or
  a throughput gain. Packed INT8 verification now runs at group widths up to
  four, and broader memory-pressure qualification remains open.
- The direct INT8 route under a diagnostic override binds the declared leaf on
  live `gfx1151`: `/ready` reports `runtime_action: diagnostic_override` with
  `effective_kv_storage: int8_per_token_head`, and the server gate's per-request
  assertions see `kv_attention_source: int8_direct` with zero persistent BF16
  mirror bytes. Reaching that route needs a context above 8192 tokens, because at
  or below that length the INT8 route deliberately keeps the exact BF16 decode
  mirror as a correctness measure.
- On this host's `Qwen3.8-27B` `Q4_K_M` artifact, whose INT8 KV quality record is
  rejected, that override-gated INT8 route can produce a different token from its
  own autoregressive route; one case on the server gate's `code_lru_cache` prompt
  differs by a single space. It reproduces identically at v0.6.0, so this release
  does not introduce it. The BF16 default is exact: all 18 gate prompts match
  between autoregressive and speculative decoding on BF16 KV.
- A long-context INT8 KV server can return HTTP 500 on a request that follows a
  concurrent autoregressive/speculative pair. The default INT8 layout keeps a
  BF16 prefix of eight full-attention layers, and a packed decode with more than
  one row routes those layers and the INT8 layers through different attention
  paths, which the packed-decode consistency check rejects. The lifecycle gate
  fails at its multi-choice check on that layout and passes all seven checks when
  the layers are uniformly INT8, which is the diagnostic layout. The concurrent
  requests themselves succeed; the failure appears on the next request. Avoid
  this combination by keeping `--max-context-tokens` at or below 8192, which uses
  a uniform layout.
- APIs and supported combinations may change before 1.0.

## v0.6.0 - 2026-09-20

Alpha release adding OCR and speech runtimes, broader dynamic-GGUF support,
and improvements to speculative decoding, prefix reuse, and serving reliability.
Model, quantization, hardware, and workload qualifications remain specific to
the combinations documented below; this is not a blanket production certificate.

### Added

- **Surya OCR 2:** torch-free image preprocessing, vision and text inference,
  full-page OCR output handling, and OpenAI-compatible HTTP serving. CPU
  reference and gfx1151 HIP implementations include request isolation,
  cancellation, and bounded attention scratch. Install `hipengine[surya]`.
- **VibeVoice-ASR:** native `LLM.transcribe()` with stateful audio encoding,
  transcription finish reasons, and request isolation. A standalone Q4_K_M
  GGUF transcription CLI embeds tokenizer and configuration assets for offline
  inference. Broader production qualification is incomplete.
- **Experimental VibeVoice TTS:** `LLM.synthesize()`, reference-voice prompting,
  a HIP acoustic decoder, diffusion head, and device-side solver. Numerical
  and generated-speech quality qualification remains partial.
- **Dynamic GGUF quantization:** Qwen3.8-27B UD-Q4_K_M and UD-Q4_K_S execution
  with compressed IQ/Q3 kernels, compact Q5/Q6 residency, artifact-aware
  admission, and optimized prefill, decode, and speculative verification.
- **Sampled speculative decoding:** temperature-based MTP acceptance on
  Qwen3.8-27B Q4_K_M on gfx1151 with BF16 KV and one through four active
  requests, including native GPU sampling, request-local random state, and
  selected-state commit. Direct-generator sampled MTP is not yet supported.
- **INT8 KV speculative decoding:** dense GGUF single-request MTP, including
  inside a wider resident server, with eager/graph verification and prefix
  checkpoint restoration. Packed multi-request INT8 MTP and compact-DMS MTP
  are not implemented; INT8 KV quality admission remains independent.
- **Serving diagnostics:** per-request speculative/AR token attribution,
  provider readiness, refusal reasons, realized group widths, and
  proposal/verification/provider-update timings.

### Changed

- Prefix reuse now includes batched suffix prefill, pooled snapshots,
  placement-aware routing, and draft-provider checkpoint restore for eligible
  cache hits. Both the direct engine and HTTP server default to radix caching.
- The server CLI defaults to BF16 KV. Compressed INT8 KV remains an explicit
  option subject to artifact-specific quality admission.
- Supported dense and MoE GGUF implementations can use automatic MTP without
  a matching benchmark row, including supported UD artifacts. Backend,
  storage, sampling, physical group/depth, and memory limits still apply.
  Configurations measured slower than AR remain excluded from automatic policy.
- MTP context is bounded by the target's allocated capacity, not a fixed
  1,023-token admission window.
- Packed workspace and private KV memory accounting follow serving capacity.
- Long-context speculative verification uses staged linear-attention kernels
  on supported gfx1151 Q4_K_M routes.
- Source archives now omit repository-only benchmark data, surveys, worklogs,
  docs, and test fixtures while retaining all wheel build inputs.
- CI checks every distribution's size before any upload, preventing a partial
  PyPI release when an artifact exceeds the project limit.

### Fixed

- Contain request-local failures where ownership permits, route unavailable
  speculative/prefill work to supported fallbacks, and return a typed 503 when
  the engine is closed.
- Bound streaming queues by output budgets and defer conflicting MTP prompt
  activation instead of failing the service.
- Keep HTTP request handling responsive while engine work waits on the GPU.
- Stop MTP at EOS without publishing extra tokens or retaining model state
  beyond the terminal prefix; preserve neighboring request cursors.
- Report explicit-only MTP as default AR at startup, and label unmeasured
  admission using evidence metadata rather than reason-string prefixes.
- Repair KV-pool growth/binding, host-upload lifetimes, recycled state
  initialization, and NaN-safe state clearing.
- Fix softmax synchronization races in EVIE, paged attention, and TimesFM.
- Withdraw the invalid gfx1151 C8/K3 automatic MTP configuration.

### Known Limitations

- Dense-Qwen prefix reuse has same-route numerical checks on gfx1151 and
  gfx1100, including separate BF16 and INT8 ownership checks. This does not
  establish equality between different prefill arithmetic paths. Disable
  prefix caching with `prefix_cache="off"` or `--prefix-cache off` when needed.
- MTP availability depends on the implemented backend, storage, sampling, and
  realized batch shape. Automatic requests can fall back to AR; explicit
  requests for unimplemented combinations return a named capability error.
- INT8 MTP does not establish INT8-versus-BF16 quality or a throughput gain.
  Packed INT8 verification, compact-DMS transactions, and broader memory-pressure
  qualification remain open.
- New OCR and speech hardware evidence is primarily gfx1151. VibeVoice ASR
  and TTS remain early implementations, not fully qualified production ports.
- APIs and supported combinations may change before 1.0.

### Added

- **Qwen3.8 Flash-Next serving surface.** The served model now covers the full
  HTTP feature set on its certified `UD-Q4_K_XL` artifact: a qualified 32K
  context, opt-in MTP with committed-token streaming, hard thinking budgets,
  per-token logprobs, multi-token stops, alternate EOS, minimum-token and
  ignore-EOS controls, JSON Schema and tool calling on both routes, up to four
  concurrent requests with per-request isolation, and a bounded multimodal
  route (one base64 PNG, blocking, BF16 mmproj sidecar). `features.multimodal`
  publishes that scope, `/ready` and telemetry report the real route and
  counters, and a refused resident configuration returns a structured `503`
  instead of a bare failure.

### Fixed

- Chat-template control tokens no longer leak into served text, and reasoning
  text is separated from the answer under every stop and streaming path.
- Concurrent MTP requests no longer tear down the resident engine, and a
  disconnected or timed-out request leaves the engine able to serve the next
  one.

## v0.5.0 - 2026-09-12

hipEngine now runs more than the Qwen 3.6 35B mixture-of-experts models: dense
Qwen models, a multimodal retrieval encoder, a time-series forecaster, and
Qwen3.8 Flash-Next on Strix Halo. Several performance choices that used to need
manual settings now happen on their own, but only where they have been measured
as safe for the model and shape in use. Hardware validation covers Radeon
RDNA 3 (`gfx1100`: RX 7900 XTX, Pro W7900) and Strix Halo (`gfx1151`: Ryzen
AI MAX+ 395 with Radeon 8060S); support and results are specific to each model
and backend. Numbers live in
[`benchmarks/README.md`](benchmarks/README.md) and the dated performance history
in [`benchmarks/CHANGELOG.md`](benchmarks/CHANGELOG.md).

### Added

- **Terminal chat.** `hipengine chat` connects to a running local server and
  discovers its model automatically. Install `hipengine[chat]` for live
  Markdown, optional reasoning display, per-turn stats, input history, and
  command completion. `/status` shows server limits, `/usage` shows token
  counts, and `/retry` regenerates a reply. Sampling, system prompts, and
  reasoning settings can be changed without leaving the conversation.
  A dependency-free plain mode is also available.
- **Visible startup progress.** Model preparation shows an approximate loading
  bar based on the increase in VRAM usage relative to the model file size.
  Terminal output updates in place; redirected logs receive periodic snapshots.
  A startup summary groups context, KV format, pool budget, and device memory.
  The bar is a memory proxy, not an exact weight-loading percentage or ETA.
- **KV pool budget controls for dense GGUF.** The shared pool starts with a
  configurable page allocation and has a growth path and prefix-cache pressure
  handling. `--kv-pool-memory-budget-mib` sets a KV-pool budget independently
  of `--max-active-requests`. `/ready` and Prometheus expose the pool's budget,
  maximum pages, and current usage.
- **Automatic dense-GGUF context sizing.** Starting the server without
  `--max-context-tokens` selects a context using available device memory and
  preparation reserves. Qualified artifacts use INT8 KV with FP32 scales;
  unsupported GGUF artifact contracts fall back to BF16.
- **Dense Qwen 27B models.** Qwen3.6-27B and Qwen3.8-27B now load, generate, and
  serve from GGUF `Q4_K_M` on both AMD backends. Qwen3.8-27B also runs in
  `Q4_K_S` on Strix Halo. Both sizes can use speculative decoding driven by the
  model's own multi-token prediction (MTP) head. Qwen3.8-27B is measured from one
  request up to eight running at once, alongside two llama.cpp HIP builds
  measured the same way.
- **Initial support for more model families.** EVIE-4.5B and EVIE-8B run
  multimodal retrieval encoding ([model record](docs/model-cards/MODEL-EVIE.md)), TimesFM
  2.5 200M and TimesFM 3.0 500M run time-series forecasting
  ([2.5](docs/model-cards/MODEL-TIMESFM.md), [3.0](docs/model-cards/MODEL-TIMESFM3.md)), and Qwen3.8
  Flash-Next 125B-A6B runs on Strix Halo
  ([survey](docs/campaigns/QWEN3.8-FLASH-NEXT-STRIX-HALO-SURVEY.md)). These are early
  ports: each record names the measured performance and the current limits.
- **The server decides when to speculate.** The default for
  `--speculative-mtp-serving` (env `HIPENGINE_SPECULATIVE_MTP_SERVING`) moved
  from `off` to `auto`. In `auto`, a request uses speculative decoding only when
  the loaded model, quantization, GPU, kernel plan, cache type, batch size, and
  prompt length all match a combination hipEngine has measured; otherwise the
  request decodes normally and the `hipengine.speculative_mtp` block in the
  response reports why (for example `backend_k0_fallback`). Use
  `enabled` to take the speculative route for every compatible request, `opt_in`
  to require `"speculative_mtp": true` per request, or `off` to switch it off.
- **A kill switch and acceptance counts for speculation.**
  `POST /v1/hipengine/speculative_mtp/rollback` sends every new request to normal
  decoding until the server restarts, while requests already running finish the
  work they have in flight. Repeated backend failures trip a circuit breaker for the affected
  model, GPU, kernel plan, and context range, and stop speculation there until
  restart; a client disconnecting or exceeding a deadline does not trip it.
  Responses that speculated report `accepted_prediction_tokens` and
  `rejected_prediction_tokens` under `usage.completion_tokens_details`, and
  `/metrics` carries matching counters, so existing speculative-decode tooling
  works unchanged.
- **Reasoning requests can speculate too.** The speculative path is token-exact
  only for plain greedy decoding, and hipEngine's host-side reasoning-budget
  enforcement breaks that. So `--speculative-mtp-thinking` (env
  `HIPENGINE_SPECULATIVE_MTP_THINKING`, per-request
  `"speculative_mtp": {"thinking": ...}`) picks the trade: `hint`, the default,
  keeps the thinking markers in the prompt but stops forcing the budget from the
  host, so a `reasoning_effort` request can stay on the exact speculative route;
  `hard` keeps full enforcement and decodes such requests normally instead. The
  policy actually used is reported in the response.
- **Pick a kernel plan explicitly, and get the fast one by default.**
  `LLM(execution_profile=...)`, `--execution-profile`, and
  `HIPENGINE_EXECUTION_PROFILE` accept `strict`, `production`, or
  `batch_invariant`. hipEngine checks that the plan's kernels and their
  plain-decoding fallbacks are installed, refuses an unregistered combination
  instead of guessing one, and reports the plan's hash in server metadata.
  Leaving it unset now selects `production` for every model, backend, and
  quantization with a certified plan, so a default run gets the measured fast
  composition instead of the exact one; models with no certified plan keep
  their previous behaviour. Use `strict` for exact arithmetic.
- **Controls for the GGUF speculative path.**
  `HIPENGINE_GGUF_MTP_VERIFY_MODE` chooses the fast candidate checker (`native`,
  the default) or the one that replays normal decoding for each candidate and
  matches it token for token (`serial_exact`, which cannot be faster than normal
  decoding). `HIPENGINE_GGUF_MTP_CANDIDATE_BUDGET` sets how many draft tokens to
  try per step, 1-4, default 3; 4 can be slower.
- **Tune how much a scheduler tick does.** Round prefill-token and decode-row
  budgets are now flags with matching environment variables, next to the
  existing `--prefill-decode-policy` and `--max-active-requests` options.

### Changed

- **Qwen3.8-27B no longer speculates by default on RDNA 3.** Measured on
  2026-09-06 at every batch size from two to eight and every draft depth from one
  to three, each against normal decoding of the same model in the same run: all
  twenty combinations were slower than normal decoding, the closest within 1%. The
  batch-size-2/depth-2 and batch-size-8/depth-3 speedups published for this model
  on this GPU are withdrawn, and the engine now decodes normally at every batch
  size. Asking for speculation
  explicitly still works. On Strix Halo, `Q4_K_M` keeps exactly one automatic
  setting: strict kernel plan, BF16 cache, one request at a time, three draft
  tokens, and prompts of 67 tokens or fewer.
- **Two device reserves are smaller.** On RDNA 3, hipEngine now sets the per-process
  scratch single-limit to 8 MiB rather than ROCm's 140 MiB, freeing 132 MiB per
  process per GPU that nothing was using; set
  `HSA_SCRATCH_SINGLE_LIMIT=146800640` to restore the old reservation. On Strix
  Halo, the default is now `GPU_MAX_HW_QUEUES=2` instead of `1`. The Laguna
  mixture-of-experts kernels were checked against two queues at short prompts.
  Neither value fixes the known long-context stall described under limits.
- **Qwen3.8-27B `Q4_K_S` on Strix Halo keeps its recurrent state in FP16** with
  FP32 accumulation. `HIPENGINE_GGUF_FP16_RECURRENT_STATE` is on for that model
  and GPU after engine and serving comparisons came out at least as fast with no
  extra memory. Set it to `0` for FP32 state. Speculative decoding and the chain
  journal still require FP32.
- **Fairer scheduling by default.** For `Q4_K_M` on both AMD backends, the
  scheduler now picks `fair` rather than `protect_decode` when
  `HIPENGINE_PREFILL_DECODE_POLICY` is unset, so a long prompt shares each loop
  tick with decoding instead of monopolising it.
- **Batched GGUF prefill and decode are on by default**
  (`HIPENGINE_GGUF_AR_PACKED_PREFILL`, `HIPENGINE_GGUF_AR_PACKED_DECODE`):
  requests that arrive together are prefilled and decoded in one pass instead of
  one slot at a time. Set either to `0` to force the one-at-a-time path when
  comparing the two. The rejected `HIPENGINE_GGUF_AR_STREAM_PREFILL` setting was
  removed.
- **Python 3.11 is the minimum supported version.** Python 3.10 is no longer
  packaged or tested, and the install requirements say so.
- **The INT8 KV route serves concurrent requests faster.** Row-batched direct
  INT8 decode now handles up to four requests in one pass. Against the same
  server serving the same requests one at a time, aggregate complete-request
  throughput rose to **1.25x at two requests** and **1.42x at four**; one
  request is unchanged (0.99x). This applies to the explicit
  `--kv-storage int8_per_token_head` route. Per-request latency still grows with
  the number of concurrent requests.
- **Long prompts on the INT8 KV route use less memory and no longer block other
  requests.** The packed prefill now runs layer-outer by default, sharing one
  BF16 oracle pair per request instead of one per retained layer: tracked peak
  memory fell by **0.438 GiB** at every multi-chunk prompt length, with identical
  generated tokens and no measured throughput regression. The same change makes
  the resumable, bounded-yield prefill the default for leased requests, so
  prefill work yields to in-flight decoding instead of running to completion
  first. Set `HIPENGINE_GGUF_PACKED_LAYER_OUTER=0` to restore the previous
  executor.
- **Published numbers were re-measured for this release,** not copied forward:
  the current rows come from runs dated 2026-08-03 through 2026-09-11, and each
  table names its model, protocol, and hardware. Rows from v0.4.0 and v0.5.0 use
  different models and protocols, so they are not an old-to-new speed comparison.
- **INT8 cache still saves no memory on dense 27B on Strix Halo.** The
  attention code INT8 cache needs is now written and checked against the CPU
  reference, but there INT8 with FP32 scales fails the short-prompt quality
  suite, and a mixed BF16/INT8 layer map that passes quality costs more memory,
  cannot use graph capture safely, and decodes about 10% slower than the BF16
  path. The default dense 27B cache stays BF16; the explicit W7900
  `int8_per_token_head` route is separately qualified.

### Fixed

- Streamed text from the speculative and GGUF paths is rebuilt one token at a
  time, GGUF special tokens no longer appear in streamed output, and a
  speculative stream stops cleanly at a special token.
- XML tool calls written by Qwen3.5-family chat templates are parsed correctly
  again.
- Fixed multi-request bugs where model state, cache ownership, graph reuse, or a
  change in request width could corrupt tokens later in a response or follow a
  request into the slot it reused.
- A request that does not qualify for speculative decoding now falls back to
  normal decoding before any GPU state changes, instead of failing or continuing
  on a route it does not qualify for. This covers long prompts,
  mixture-of-experts drafts, and speculative graphs beyond their supported length.
- Fixed teardown and cancellation in the speculative path so in-flight work
  finishes and its cache memory is released on client disconnect and server
  shutdown.

### Known limitations

- hipEngine uses one GPU. Multi-GPU inference and CPU model inference are not
  implemented.
- GGUF support covers the listed model families only; hipEngine does not run
  arbitrary GGUF architectures. See the model guides for per-model limits.
- NVIDIA Blackwell support is single-request Maple generation through the Python
  API. CUDA serving and multi-request execution are not ready.
- Maple uses greedy generation only.
- Repeated 128K-context runs on Strix Halo can still stall with low power draw
  and no progress, so no 128K number is published. A model's advertised context
  length is not a hipEngine support claim, so set a conservative server limit.
- What Qwen3.8-27B tolerates on a 24 GB card is unmeasured, and INT8 cache shows
  no saving there. The probe that would answer this needs its measurement gaps
  closed before any limit can be published
  ([capacity notes](docs/campaigns/QWEN38-27B-GFX1100-24GB-CAPACITY.md)).
- Many simultaneous requests work but are not inside latency targets. On Strix
  Halo, Qwen3.8-27B passes its one-to-eight physical and one-to-thirty-two
  logical request checks, yet at 32 requests it reaches 10.590 tok/s with an
  18.617 s 95th-percentile first-token time, and 0 of 3 target runs pass.
- Automatic speculation covers only narrow measured shapes: Qwen3.8-27B
  `Q4_K_M` on Strix Halo with one request at a time and prompts of 67 tokens or
  fewer, and two qualified Qwen3.6 batch sizes on the W7900. Everything else
  decodes normally unless you ask for speculation explicitly.
- Learned cache eviction (DMS) and reusable prompt-prefix state stay off by
  default wherever they are not qualified.
- Published wheels are Linux x86-64 and require glibc 2.39 or newer, such as
  Ubuntu 24.04. ROCm 7.x is the recommended AMD runtime for this release.
- APIs and supported combinations can still change before 1.0.

## v0.4.0 - 2026-08-10

This is a large alpha release focused on making hipEngine useful for more local
models and more than one request at a time. It adds Laguna S 2.1, Maple-Preview,
and native Moonshine ASR runtime work, broadens Qwen GGUF support, and introduces
experimental CUDA paths on NVIDIA Blackwell. AMD RDNA 3 and RDNA 3.5 remain the
primary platforms.

### Added

- Added public loading, text generation, streaming, chat, reasoning, and tool
  support for Laguna S 2.1 `Q4_K_M` on Ryzen AI MAX+ 395 / Radeon 8060S
  systems. The matching Laguna DFlash model is available as an explicit option;
  normal autoregressive generation remains the default.
- Added direct support for the official 2-bit Maple-Preview checkpoint on
  `gfx1100` and `gfx1151`. AMD generation can share one resident model across
  multiple active requests and reclaim finished or cancelled request slots.
- Added experimental `cuda_sm120a` support for single-request Maple generation
  on NVIDIA Blackwell. This path loads the same 2-bit checkpoint directly and
  uses native CUDA prompt processing and generation kernels.
- Added native Moonshine ASR runtime and kernel work for Radeon 8060S and NVIDIA
  Blackwell, including a tuned FP16 decoder and a torch-free CUDA encoder. A
  public audio-to-transcript API remains under development.
- Added Qwen3.5/Qwen3.6 GGUF support for additional common and importance-matrix
  formats, including `Q4_K_S`, `UD-Q3_K_M`, and `UD-Q4_K_M` where listed in the
  model support table.
- Added resident multi-request execution for supported Qwen GGUF and PARO
  routes. The engine chooses only request widths that passed the corresponding
  correctness checks.
- Added device-side GGUF sampling, reusable prompt-prefix state, stop-safe
  streaming, exact generated token IDs in streaming responses, and more
  detailed tokenizer and request timing.
- Added opt-in speculative providers and a complete native Qwen GGUF
  speculative cycle. These routes remain explicit when output differs from
  normal generation or when the speed benefit is not reliable.

### Changed

- Improved Qwen GGUF and ParoQuant prompt processing, generation, memory
  ownership, and multi-request throughput on both AMD backends. The current
  measured results and full test conditions are in
  [`benchmarks/README.md`](benchmarks/README.md).
- Improved Laguna loading, prompt processing, generation, and server latency
  through native kernels and resident session reuse.
- Changed GGUF text encoding to use the Hugging Face `tokenizers` library while
  keeping model execution torch-free.
- Rewrote the root README around practical installation, model/GPU
  compatibility, first server startup, and plain-language limitations.
- Clarified the Qwen format choice: optimized ParoQuant W4 remains the slightly
  faster and lower-memory option for Qwen3.6 35B-A3B in current AMD tests, while
  ongoing compatibility work now focuses on GGUF.

### Fixed

- Fixed several multi-request state, KV-cache ownership, graph-reuse, and
  request-width transition bugs that could affect later tokens or reused
  request slots.
- Fixed cancellation and disconnect cleanup so streaming requests release their
  reservations and background work reliably.
- Fixed sampled GGUF prefill, end-of-sequence handling, structured output, and
  Qwen tool-call cleanup across resident and streaming paths.
- Fixed long-prompt and sliding-window state handling for the newly supported
  Laguna and Maple paths.

### Known limitations

- hipEngine still uses one GPU. CPU model inference and multi-GPU inference are
  not implemented.
- GGUF support is model-specific; hipEngine does not yet run arbitrary GGUF
  architectures.
- CUDA text-generation support is limited to direct, single-request, greedy
  Maple generation. CUDA HTTP serving and multi-request execution are not
  included in v0.4.0.
- Moonshine currently exposes internal runtime and benchmark surfaces rather
  than a public audio-to-transcript API.
- Maple sampling is greedy-only. Model-advertised maximum context lengths are
  not blanket hipEngine support claims.
- Speculative modes can trade output equivalence for speed and remain opt-in
  where appropriate.
- Published wheels are Linux x86-64 and currently require glibc 2.39 or newer.
  ROCm 7.x is the recommended AMD runtime for this release.

## v0.3.0 - 2026-07-13

Minor release expanding hipEngine from the initial resident PARO/GGUF runtime
into a substantially broader Python and OpenAI-compatible serving surface, with
normal sampling, local-agent features, exact token accounting, and guarded
speculative decoding.

### Added

- Expanded the public Python API with `LLM.generate_detailed()`,
  `stream_detailed()`, `stream_many_detailed()`, tokenizer helpers, resolved
  backend/quant inspection, and a model-owned detailed MTP route. Detailed
  outputs can carry exact generated token ids, per-token logprobs, structured
  finish details, and backend execution telemetry.
- Added normal sampling for the PARO and GGUF generators: `top_k`, `min_p`,
  repetition/presence/frequency penalties, logit bias, token suppression,
  deterministic seeds, minimum-token/EOS policy, token and multi-token stops,
  logprobs/top-logprobs, and `n>1` choice lowering. Supported PARO request
  shapes use the native GPU sampler by default; other shapes fail over to the
  host sampler with explicit fallback metadata.
- Added exact token-id prompts to direct generation and non-streaming text
  completions. Responses expose exact prompt hashes/counts and generated-token
  accounting so usage and benchmark tooling do not need to re-tokenize decoded
  text.
- Added OpenAI-compatible tool calling, including `tools`, `tool_choice`,
  parallel-call policy, streaming argument fragments, tool transcript
  validation, strict JSON Schema result validation, and stable invalid-tool
  diagnostics.
- Added structured-output result validation for JSON object/schema, guided
  JSON, choice, regex, and unified-diff requests. Object-root JSON can use
  tokenizer-lowered close-suffix forcing when safe; this is not full
  grammar-constrained decoding.
- Added Qwen thinking/no-thinking controls, reasoning-effort and token-budget
  aliases, host-sampler soft/hard thinking closure, EOS suppression while
  reasoning, and separate reasoning-content/token telemetry.
- Added request deadlines, cooperative cancellation, deterministic buffered
  continuation handles, app-local transcript sessions, session
  fork/rollback/snapshot operations, and `new_session` /
  `truncate_oldest_visible` context-overflow policies.
- Added `/ready`, `/v1/hipengine/capabilities`, session-management, tokenizer,
  token-counting, and context-fit endpoints. Optional Prometheus output exposes
  generation queue, request, scheduler, and KV-pool counters.
- Added compatible-request coalescing, prompt-list batching, per-row request
  ids/seeds, queue and active-request admission caps, `n>1` lowering, detailed
  choice timing ownership, and generation-shape metadata.
- Added native Qwen3.6 GGUF NextN/MTP loading, proposal, verification,
  acceptance, commit, and public detailed-generation support. The server has a
  guarded, explicit, non-streaming greedy `llama-compat` MTP route for GGUF
  models with NextN tensors. Native DFlash loading, drafting, verification, and
  benchmark/runtime building blocks are also available in-tree.
- Added state-bound GGUF decode-graph admission on gfx1100 for supported greedy
  windows of at least 24 transitions. Shorter, sampled, streaming,
  unsupported-KV, and rollback-sensitive routes remain eager.
- Added a top-level `hipengine` console command. `hipengine serve` launches the
  OpenAI-compatible server, `hipengine bench` lists or launches packaged
  benchmark helpers, and `hipengine version` reports package metadata.

### Changed

- FastAPI/Uvicorn server dependencies now install by default because most users
  want the OpenAI-compatible API. The old `hipengine-server` console script has
  been replaced by `hipengine serve`.
- `LLM(..., quant=)` and the server now default to `quant="auto"`, allowing the
  selected model plugin to choose its registered PARO or GGUF quant route.
- Chat requests that omit `max_tokens` now use a bounded, configurable 4096
  token default, clamped to remaining admitted context. Set
  `--chat-default-max-tokens auto` to retain the v0.2.2 full-remaining-context
  behavior.
- Unknown top-level generation parameters are rejected instead of being
  silently ignored. Optional feature failures use a stable OpenAI-compatible
  error taxonomy and capability manifest.
- Server and benchmark output now distinguish queue width, backend call width,
  verifier rows, timing ownership, sampler execution, and exact token counts.
  Production PARO batch routing fails closed to exact width-1 sessions when a
  native width does not pass the independent single-request oracle.
- Refreshed the retained W7900/gfx1100 README toplines with a clean six-shape
  PARO/GGUF/llama.cpp matrix, a W7900-local GGUF state oracle, corrected
  whole-device VRAM scope, and current PARO context-capacity evidence. The
  accepted rollup and exact commands are preserved in
  `benchmarks/results/2026-07-12-w7900-v030-8116c453-summary.json`.
- Corrected gfx1100 speculative-decode economics against production graph AR.
  Exact/default and explicit `llama-compat` MTP remain functional but no longer
  beat the fastest same-protocol autoregressive route on W7900; older
  eager-denominator speedup rows are historical only.

### Fixed

- Missing Hugging Face repo IDs now report that the full model ID is absent from
  the local cache instead of falling through to a misleading partial-path
  `config.json` error.
- Qwen PARO generation now recognizes the tokenizer/model EOS set, including
  `<|im_end|>` as well as `<|endoftext|>`, instead of continuing chat output to
  the length limit.
- Fixed GGUF decode-graph replay and speculative block-commit lifecycle bugs,
  including stale graph reuse after resident-state mutation.
- Hardened PARO/GGUF sampling, stop handling, exact usage accounting, tool-call
  parsing, session transcript validation, context admission, and startup scratch
  probes across eager, streaming, sampled, and speculative paths.

### Known limitations

- Production PARO native `c>1` decode remains disabled because current native
  candidates do not pass the independent `c=1` token/state/KV oracle. The HTTP
  batcher can coalesce requests, but this release does not claim true continuous
  decode or native multi-request throughput.
- GGUF MTP serving is explicit, non-streaming, greedy-fast, and uses the
  accuracy-traded `llama-compat` contract. Exact/default MTP serving and
  streaming MTP remain future work; automatic requests use exact AR fallback.
- Tool calling and structured outputs are prompt-and-parse/result-validation
  features, with limited safe token forcing. Full grammar-constrained decoding
  is not implemented.
- App-local sessions and continuation handles re-render/re-prefill transcript
  text; they do not save or reuse resident KV state.
- PARO 256K INT8 KV physically allocates below the 24 GiB portability gate, but
  fails the required Qwen3.6 128K/128 rollout quality gate. It is an allocation
  capacity result, not a supported or usable inference route.
- Tensor parallelism and other multi-GPU execution remain unimplemented.

## v0.2.2 - 2026-05-26

Patch release improving server startup context preallocation, KV memory
admission, and request defaults.

### Added

- Server-wide resident context/KV preallocation controls:
  `--max-context-tokens`, `--kv-storage`, `--kv-scale-dtype`, and
  `--kv-scale-granularity`. Eager startup prepares the resident PARO session for
  the configured context, and requests beyond that context or with a different
  KV policy are rejected instead of resizing/reloading the model.
- Automatic server context sizing when `--max-context-tokens` is omitted: after
  resident weights load, the runtime estimates the selected KV dtype plus
  persistent context metadata and preallocates
  `min(model_max_context_tokens, allocatable_context_tokens)`.
- Fast PARO retained-KV capacity estimate during resident session build. The
  runtime uses current `hipMemGetInfo` after model weights load to report the
  estimated max context for the selected KV dtype and for INT8 KV, warning when
  INT8 still falls below the model's advertised max context.

### Changed

- Chat requests that omit `max_tokens` now use `max_tokens=auto`, meaning the
  remaining admitted context (`max_context_tokens - prompt_tokens - 1`).

### Fixed

- Clean up partially-built PARO resident sessions if capacity preflight or
  allocation fails, avoiding leaked resident buffers on startup/admission OOM.

## v0.2.1 - 2026-05-25

Patch release improving server session management, streaming, and
OpenAI-compatible reasoning output.

### Added

- Eager model warmup on server startup: the configured model and a short
  warmup generation run before uvicorn reports ready, so the first real
  request does not pay load/compile cost. Controlled by `--eager-load` /
  `--no-eager-load` (default: on), `--eager-load-prompt`, and
  `--eager-load-max-tokens`, with `HIPENGINE_EAGER_LOAD`,
  `HIPENGINE_EAGER_LOAD_PROMPT`, and `HIPENGINE_EAGER_LOAD_MAX_TOKENS`
  environment variable equivalents.
- `LLM.stream()` method for single-prompt token-by-token generation when
  the underlying text generator supports it.
- Reasoning-content splitting for chat completions: `<think>…</think>`
  spans (Qwen/DeepSeek-style) are now separated into
  `message.reasoning_content` (non-streaming) or `delta.reasoning_content`
  chunks (streaming), matching the OpenAI reasoning-content convention.

### Changed

- PARO text generators and their resident sessions are now cached on the
  `LLM` instance and reused across requests. Session capacity is bucketed
  (floor 4 Ki tokens, configurable via `HIPENGINE_SESSION_MIN_TOKENS` and
  `HIPENGINE_SESSION_BUCKET_TOKENS`) so normal chat-history growth does not
  force reallocation every turn.
- Chat `stream=true` now yields token-level SSE chunks from the resident
  decode loop instead of buffering the full response and wrapping it in a
  single SSE frame.
- Chat completions default `max_tokens` raised from 16 to 8192 so clients
  that omit the field get usable reply lengths, including verbose
  chain-of-thought reasoning.

### Fixed

- Fixed `LLM.generate()` re-resolving the generation factory on every call,
  which discarded generator-local caches and caused the PARO resident
  session (layer weights, KV buffers) to be allocated and freed per request.

## v0.2.0 - 2026-05-25

Minor release for the GGUF runtime path and W7900 benchmark refresh. GGUF is a
meaningful new model-loading surface rather than a patch-level fix, so this
supersedes the previously planned v0.1.2 patch.

### Added

- Added Qwen3.6 35B MoE GGUF support for `Q4_K_M` and `Q4_K_S` model files,
  including resident GGUF loading, bulk prefill, graph-replay decode,
  decode-repacked T16 layouts, and WMMA/GEMV fast-path controls used by the
  W7900 benchmark profile.
- Added `docs/ENVS.md` as the canonical environment-variable reference, including
  TheRock ROCm process setup, cached-build profiling guidance, and safe GGUF
  benchmark profiles.
- Added a persistent README sweep harness that loads each hipEngine model once
  and runs repeated in-session workload measurements, matching llama-bench-style
  repetition without multiplying model load/decode-repack time by every shape.

### Changed

- Refreshed W7900 README performance tables with 5-run persistent-session medians
  for packed PARO and GGUF Q4_K_S while keeping the existing llama.cpp HIP/Vulkan
  comparison rows unchanged.
- Documented the current GGUF tradeoffs: higher one-time load cost and resident
  memory from decode-repack, Q4_K_S preferred for tighter VRAM budgets, and
  performance still behind PARO on some shapes while already competitive in the
  broader W7900 comparison.

### Fixed

- Fixed the PARO resident prefill workspace-overlap regression that shipped in
  v0.1.1: short and mid prompts now keep prefill workspaces resident through
  32K tokens, restoring 512/128-class prefill throughput while retaining the
  long-context memory-saving path for prompts above 32K when active chunking
  splits the prompt.
- Fixed GGUF non-split full-attention decode in max-context persistent sessions
  by launching the context kernel with the active decode context instead of the
  session's maximum allocation length.

### Known limitations

- GGUF support remains alpha: production correctness and performance coverage is
  strongest for the documented Qwen3.6 35B MoE Q4_K_M/Q4_K_S paths on gfx1100,
  and other GGUF quants/models require local validation.
- GGUF model load is slower than packed PARO on the same host because current
  decode-repack happens on load and is not yet cached on disk.

## v0.1.1 - 2026-05-19

Patch release focused on long-context memory documentation and the INT8 KV cache
bring-up that landed after v0.1.0.

### Added

- INT8 KV cache policy controls and dispatch coverage for Qwen/PARO resident
  inference paths, including CPU/layer/E2E correctness gates and memory audits.
- Documented Qwen3.6 packed PARO memory rows for 128K BF16 KV, 128K INT8 KV, and
  256K INT8 KV on W7900/gfx1100, with retained-KV and loaded-weight VRAM notes.

### Changed

- Reduced the 256K INT8 KV tracked allocator high-water mark below the 24 GiB
  class target by releasing/reusing prefill scratch and AOTriton query buffers.
- Clarified that packed vs unstripped PARO checkpoint size does not translate to
  meaningfully different resident model-weight VRAM for the current text runtime.

### Known limitations

- INT8 KV correctness is gated by deterministic fixtures and layer probes; it is
  not yet a long-rollout perplexity or compounding-error study.
- Qwen3.6 packed throughput rows remain diagnostic pending a promoted public
  `LLM.generate()` correctness/repetition gate.

## v0.1.0 - 2026-05-18

Initial public alpha release.

### Added

- Torch-free Python runtime hot path for local ROCm inference bring-up.
- Plugin registries keyed by model/backend/quant/layer variants.
- HIP backends for `gfx1100` and `gfx1151`, plus `backend="auto"` detection with
  `HIPENGINE_BACKEND` force override guidance for nearby targets.
- Qwen3.5/Qwen3.6 PARO W4 runtime path, JIT HIP build/cache plumbing, AOTriton
  prefill runtime packaging, and OpenAI-compatible server entry point.
- CPU reference kernels and focused correctness/performance documentation.

### Packaging

- PyPI project name: `hipengine`.
- Python import package: `hipengine`.
- Canonical repository/wordmark: `hipEngine`.
- Release wheels are Linux x86-64 `manylinux_2_39` platform wheels because the
  package bundles a ROCm/AOTriton shared-library runtime; ROCm runtime libraries
  remain external system dependencies.

### Known limitations

- Alpha-quality API and model coverage; expect sharp edges outside the documented
  Qwen/PARO paths.
- Default supported GPU targets are `gfx1100` and `gfx1151`; other AMD targets
  require explicit backend forcing and local validation.
- Model weights are not distributed with the package.
