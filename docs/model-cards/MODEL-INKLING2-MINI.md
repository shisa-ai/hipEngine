---
status: current
owns: Inkling 2 Mini checkpoint selection, packed GGUF text generation, draft verification and measured coverage.
---
# Inkling 2 Mini

For text generation on Radeon Pro W7900 or Radeon 8060S, use the mainline
`UD-Q4_K_M` GGUF. Both backends use the production profile by default. The
packed generator keeps the experts on the GPU and can stream ordinary tokens.
It does not accept image input. The original-checkpoint implementation has
separate CPU reference and vision code; its inputs are not interchangeable
with the packed GGUF.

## Generate text

```python
from hipengine import LLM, SamplingParams

llm = LLM(model="/models/inkling2-mini/Inkling-2-Mini-UD-Q4_K_M.gguf")
try:
    outputs = llm.generate("Write a short greeting.",
                           SamplingParams(temperature=0, max_tokens=64))
    print(outputs[0])
finally:
    llm.close()
```

For serving, pass the same local file to `hipengine serve --model`. Start
with a short request before increasing the context or the number of clients.
The [long-context report](../campaigns/INKLING2-LONG-CONTEXT.md) separates
first-text latency from decode throughput. Its W7900 HTTP comparison used
one request, no drafting and no prefix reuse. It does not measure batch speed.

Requests that decode at the same time share one pass in `production`, up to
eight of them. Each gets the answer that it gets alone, to the bit. On Strix
Halo two, four and eight requests together reach
[50, 62 and 71 tok/s](../../benchmarks/experiments/2027-01-01-inkling2-shared-rows-8z5aqmA25eOh.md), and one reaches 41
(code prompts, 96 tokens, single runs).

## Reasoning controls

The Inkling 2 Mini template (`Inkling-2-Mini-UD-Q4_K_M.gguf`) maps effort
names to a numeric level: `none` 0.0, `minimal` 0.1, `low` 0.2, `medium` 0.7,
`high` 0.9, `xhigh` 0.99, `max` 0.99; default 0.9 (`high`). Because `xhigh` and
`max` render the same prompt, the native levels are `minimal`, `low`, `medium`,
`high`, `max`, and `xhigh` is reported as rounded to `max`. The model-owned
embedded-template renderer is used for chat; off maps to `none`. Effort 0 is
only a hint: live on gfx1151 (greedy, 2026-12-22) the model still opened its
thinking channel on 6/6 probe prompts, so off also suppresses the
`<|content_thinking|>` token, which gives zero reasoning. The chat parser maps
the thinking channel to `reasoning_content`, text parts to `content` and
`<|content_invoke_tool_json|>` parts to tool calls. Thinking budgets are
unsupported and explicit budget fields return a parameter-specific HTTP 400
before sampling. Structured output (JSON schema, regex, choice) and tool calls
are constrained by an llguidance grammar in Inkling's message framing, with
reasoning on or off; speculative (DSpark) requests refuse a grammar. The
capability report marks off as `template_and_token_suppression`. See
[Reasoning controls](../reference/REASONING-CONTROLS.md).

## Optional DSpark verification

The GGUF provider is `dspark`. Supply its matching draft GGUF separately
with `draft_model` and select `speculative_provider="dspark"`. Use a
non-streaming speculative request. The target verifies candidates serially;
verified tokens cannot be streamed incrementally. When the answer repeats
text from the prompt or an earlier part of the answer, a copy can replace a
DSpark prediction. The target still selects every token and supplies DSpark
with the hidden state of each committed step. A candidate budget above
the sidecar's block limit raises an error. Omit the drafter for ordinary
streaming or to establish an autoregressive baseline.

## Coverage

- [W7900 decode](../../benchmarks/results/2026-12-14-w7900-inkling2-long-decode.json):
  local and HTTP measurements, commands and output checks.
- [Radeon 8060S](../../worklog/entries/20261217T033229.529942Z-lhl-inkling2-consolidation-f1a806.md):
  paired production runs at prompt lengths from 47 through 32,768 tokens,
  including additional English and Japanese prompts.
- [W7900 follow-up](../../worklog/entries/20261217T171941.986219Z-lhl-inkling2-mini-d402c1.md):
  the short request reproduced all 128 token IDs after integration.
