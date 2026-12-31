---
status: current
owns: Qwen3.8-27B dense GGUF chat and reasoning-control mapping.
---
# Qwen3.8-27B

Qwen3.8-27B is a dense Qwen3.x GGUF model. The Qwen3.5/3.8 GGUF generator
renders the artifact's embedded chat template directly through its model-owned
`render_chat_prompt` path.

## Reasoning controls

The template accepts `low`, `medium`, and `xhigh`, remaps `high` to `xhigh`,
and defaults to `xhigh`; `enable_thinking=false` pre-closes the thought block.
Standard names resolve by nearest native level: `minimal`/`low`→`low`,
`medium`→`medium`, and `high`/`xhigh`/`max`→`xhigh`. Off aliases send
`enable_thinking=false` without an effort. Effort-derived thinking budgets
apply because the generator declares thinking-budget support. See
[Reasoning controls](../reference/REASONING-CONTROLS.md) for the contract,
response metadata, and capability payload.

The campaign record and open live-parity items are in
[REASONING-CONTROLS.md](../campaigns/REASONING-CONTROLS.md#qwen38-27b).

## MTP verification memory

With one configured slot and the default MTP depth, repeated text can supply
up to five drafts. The verifier uses the same six rows as an extended neural
proposal, including the root token. With more slots, a lone request can still
copy up to seven tokens because the verifier already holds a batch of rows.
An explicit depth disables adaptive extension and copying.

## DFlash2 speculative decoding

The `dflash2` provider runs the z-lab DFlash2 drafter against this target on
gfx1151 and gfx1100:

```bash
hipengine serve --model Qwen3.8-27B-Q4_K_M.gguf --backend hip_gfx1151 \
  --speculative-provider dflash2 --draft-model /path/to/Qwen3.8-27B-DFlash2
```

On a W7900 use `--backend hip_gfx1100`. A live greedy request on that backend
served 32 tokens through `qwen35_gguf_dflash2_block`, accepting 26 of 30
proposed drafts; the sampled-row live test also passed with exact own-row
logits. The throughput comparison below remains the gfx1151 measurement.

With DFlash2 configured, requests use it by default, up to four at a time.
They share its weights and one target check per cycle. Each request needs
about 220 MB for its own draft context. The shared check holds up to 4 GB while
two or more requests run. With less memory they take turns. A fifth request
joins the ordinary AR batch instead of waiting, as does one with
`"speculative": false`, a grammar, `n` above 1 or INT8 KV.
`"speculative": true` insists on it, and queues or fails rather than fall back.
Startup loads the drafter. Sampling, penalties, thinking budgets, stops,
logprobs, JSON mode and tool calls are supported: each verified position is
selected by the AR sampler, and drafts are kept while they equal the selection.
Greedy output can differ from AR at near-ties, and a seeded sample can differ
where a draw lands on a probability boundary, because block and single-row
target kernels round differently. Repeats of one request are exact.

A following turn resumes from the longest stored prefix that matches, even after
other conversations. DFlash2 starts storing state at 128 tokens read by the
target. The last token of a reply has been selected but not read yet, so a
109-token prompt and a 17-token reply count as 125, not 126. That short turn
will be read again. The provider can store state near the end of the prompt,
at the end of the reply, and where an earlier prompt diverged, such as after a
shared system prompt. Each stored state takes about 0.2 GiB, plus the K/V rows
that the one before it lacks. The store normally budgets a quarter of free
memory. It can use up to half to fit one full context, with a 32 GiB cap.
`HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES` replaces this budget.
`--prefix-cache off` disables reuse.
`usage.prompt_tokens_details.cached_tokens` reports the reused tokens.
Resuming rounds differently from one full prefill, as any other chunk split does.

Not implemented: drafting for requests with a grammar.

It is faster than the built-in MTP head for one short request (31.8 against 26.6
tok/s) and for edits of given code with up to four requests (63.7 against 49.3 at
four). The MTP head is faster for four short questions (45.8 against 40.7), for
two or more long prompts, and for eight requests of any kind, so it is the default.
Measured on a Radeon 8060S (`gfx1151`) in total tok/s with prompt reading.

Without an external drafter, the built-in MTP head drafts three tokens per cycle. A lone
greedy request drafts two more when the first three are likely right: 29.2
against 27.9 tok/s. `--speculative-candidate-budget` fixes the depth instead.

Measurements are in `benchmarks/experiments/` under `dflash2-qwen38-provider`,
`dflash2-serving-controls`, `dflash2-verify-width`, `dflash2-q4-ffn`, `dflash2-prefix-reuse`
and `mtp-confident-extension`.
