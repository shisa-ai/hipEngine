---
status: current
owns: How a drafter chooses its depth and copies repeated text, what a new drafter must offer to get both, and which models have them.
---
# Drafting: depth and copies

A drafter proposes tokens and the target checks them in one pass. Two things in
[`hipengine/speculative/draft_policy.py`](../../hipengine/speculative/draft_policy.py)
make this faster for any model. Use them in a new drafter's cycle. Do not write
another lookup or another depth rule.

- **`CopyDrafts`** proposes tokens from the prompt or the answer when the last
  tokens stood there before. The drafter does not run for them. It also finds a
  prompt that the answer repeats in another form: a file listing without its line
  numbers, text escaped for JSON, or the lines of a diff. After a match of
  24 tokens or more it copies up to the limit. For shorter matches the default
  is four tokens, and `sure=True` leaves them to the drafter. That is right for a
  good one: with such copies Qwen4 needed 37 checks instead of 29 for JSON with
  changed prices, and Gemma 4 38. Glimmer instead copies up to the depth it
  would check that cycle, so a match can replace the neural draft without
  widening the check.
- **`ChainPolicy`** ends a chain by the product of the probabilities that the
  drafter gives its own drafts: below `draft_on` no further draft is made, and
  one that takes the product below `check` is not checked. The thresholds belong
  to a drafter and to how it estimates: drafters are surer than they are right,
  and the best scores of vocabulary blocks overstate that more than the 16 best
  tokens do. Of the chains that the Qwen4 head gives 0.75, 60% are right. Choose
  them by paired runs, not as if they were the odds, and again when a draft or a
  check gets cheaper.

The target's own law selects every token, so neither changes what is sampled.

## What a drafter must offer

| For | It needs |
| --- | --- |
| Both | Room for the deepest check: the request's reserve, KV rows, captures and the declared `max_candidate_count` must hold `COPIED_DRAFTS + 1` rows. |
| Copies | A way to read accepted tokens that it did not draft, with **the target's** hidden rows of that check (`read_checked_tokens`). A drafter without state of its own needs nothing. |
| Copies | A call to `observe(accepted)` after every check of a copy. |
| Depth | The probability of its best token. `top_probability` takes it from the scores of its rivals: the 16 likeliest tokens of a screened head (`runtime/qwen4_exp_head.draft_screen`), or the block maxima that the argmax leaves behind. Neither needs another pass over the vocabulary. |

An explicit depth is a bound for both. They go beyond it only where nobody chose
one (`speculative_candidate_budget_is_default`).

## Several requests at once

Requests that draft share one pass of the target with each other and with those
that do not. The same file has what that takes:

- **`Drafts`** holds what a request offers, with the chance of each token that it
  and all before it are right.
- **`rows_worth_checking`** gives the rows of the pass to the likeliest drafts of
  all requests, as long as one more row yields more tokens per time. A request
  can end up with no draft in a pass, never with no row.
- **`CycleCosts`** says what a pass costs by requests and rows. Take fixed
  proportions from a measurement, not live times, or answers differ from run to run.
  Beyond some number of rows most weights are read anyway, and a row more costs less
  (`even`, `further`). **`MeasuredCosts`** takes the measured widths themselves, which
  Qwen4 uses: its passes switch kernels at some widths, and no single line fits that.
  Measure the widths again when the kernels of a pass change. `fits` keeps the passes to a few sizes, so that they run from
  recordings.
- **`DraftPace`** remembers what the drafts of a request yield and cost. A request
  starts with what the last ones of the server saw (`common`), and the first one with
  hope, which comes back after a while without drafts. Each request may try one draft
  where nobody else drafts.
- **`worth_drafting`** decides in each pass, for all requests together, who runs its
  drafter: those with which the product of all speeds is the highest. Total tokens
  are not enough, as easy text then slows down the others. Requests that wait for
  their prompt to be read count as well. Where a drafter works for several requests in
  one pass, `price` gives the cost of a draft by the number that would draft.

[`qwen4_exp_request_drafts.py`](../../hipengine/generation/qwen4_exp_request_drafts.py)
puts them together for one request. A drafter with `propose_together` answers for all
requests that draft in a cycle at once. For chains, such as the Qwen4 MTP head, each of its passes
drafts one token for every request that goes on
([`qwen4_exp_mtp_slots.py`](../../hipengine/runtime/qwen4_exp_mtp_slots.py)). What it needs from a drafter beyond the table
above is `propose_likely`, which returns the drafts, their chances and what they cost.

Qwen4 reserves one row for each request that needs a target step. An ordinary
request that just finished takes none. Nobody drafts for rows that are not there:
requests with a fixed depth share what is left, and take turns where it is less than
a row for each. A request without drafts still commits the target step, which costs
no more than a plain one, and catches up from the target's hidden rows or taps before
it drafts again.

The Qwen4 MTP head and Qwen4 DFlash2 can score the first 98,304 of 248,320
tokens while recent text stays in that part of the vocabulary
(`prepare_draft_vocabulary`). Check the number of target rounds before using
that cutoff elsewhere. [On Glimmer](../campaigns/GFX1100-GLIMMER-CITRI.md#recheck-the-merged-glimmer-baseline),
it made each round cheaper but increased total generation time.

Start with `ChainPolicy()` and tune it on prompts that are not in the report.
A check that costs little for each more row wants lower thresholds.

## Who has them

The original measurements are on a Radeon 8060S (`gfx1151`). See also the
W7900 (`gfx1100`) checks for [full Qwen4 passes](../../benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md)
and [Glimmer copies](../campaigns/GFX1100-GLIMMER-CITRI.md#integrate-the-shared-draft-policy).

| Route | Copies | Depth |
| --- | --- | --- |
| NemoChonk MTP | up to 7 | probability, up to 5; several requests share [one check](../MTP-SERVING.md#nemochonk--mistral-large-5-model-owned-sequential-drafter) |
| Qwen3.8-27B MTP | up to 5 with one configured slot, 7 with more | 3, extended to 5 by probability |
| Qwen3.6-35B-A3B MTP | up to 7 | 2 |
| Qwen4-35B, Qwen3.8 Flash-Next MTP | up to 7, after 24 matching tokens | probability (0.75, 0.45), up to 5; several requests share a check of up to 64 rows, where a copy has up to 31 tokens. On Qwen4-35B they also draft in one pass |
| Qwen4-35B DFlash2 | up to 7 | selector's scores and the cost of a check on each GPU; several requests share a check of up to 64 rows, where a copy has up to 31 tokens |
| Qwen3.8-27B DFlash2 | up to 7 | selector's probability, at least 0.25; several requests share a check and its rows go to the likeliest drafts of all |
| Gemma 4 MTP | up to 7, after 24 matching tokens, also in packed requests | probability (0.85, 0.7), up to 5 |
| Muse Glimmer DFlash | up to 15 | adapts to acceptance on the exact path; `production` and `fast` use 15 with INT8 checks when the block allows it. Sampled requests on gfx1100 `production` keep the exact path. An explicit budget fixes the depth on both. |
| Muse Glimmer SoloSpec | up to 11 in a wider check; up to 6 after a short match, and only if it starts with the drafts' first token | six tokens as a tree, by the adapted model's probabilities. An explicit budget changes the six and keeps copies within it. |
| Laguna DFlash | up to 7 | 4 |
| Inkling DSpark | serial text verification only, up to the configured depth; a copy saves the draft but not the target step | fixed |
| PARO MTP | only when the copy fills the planned depth; the target still checks at most four rows including the root | fixed, up to 3 |

The measurements are in `benchmarks/experiments/2026-12-29-*`.

## Comparing with another engine

Measure both engines with and without drafts, on the same prompts and in turns, and look at the gain of each:
`scripts/load_bench.py` for every engine, then `scripts/drafting_gain.py` over the results. The speed with drafts alone
does not say whether the target or the drafting is behind. The last such table is that of
[Qwen4-35B beside Gufo](../../benchmarks/results/2026-12-31-qwen4-35b-gufo-matrix/README.md).

## What went wrong before

- **Hidden rows.** A drafter that read copied tokens with its own hidden rows, or
  with rows of an older check, went on working but was accepted far less. Compare
  acceptance after a copy with acceptance before it.
- **Recorded graphs.** A recording holds buffer addresses and the context it was
  made for. Record again when either changes. A buffer that grows with the rows
  must have its full size before the first recording: a graph for two rows once
  wrote into memory that had been freed for four.
- **Kernels.** Measure a kernel inside a real check. One that was four times as
  fast by itself gained nothing, because the check already used another.
- **Each request for itself.** Four requests that draft side by side can gain where
  one alone does not. When each took its own pauses, they never drafted together again.
- **More drafts are not free.** From four requests on, NemoChonk Nano is as fast or
  faster without drafts. Automatic drafts pause at the fourth occupied
  slot on Nano and the fifth on ternary Flash. Queued requests do not count.
  To resume, the head reads each token
  chosen in the meantime with the preceding target row. It keeps at most one
  batch of these pairs, reading a full batch without predicting a token when
  it needs the space. The target and sampler never repeat a step.
- **A second pass.** A pass can hold few rows. Three NemoChonk Nano requests with three
  drafts each needed two, and lost 28 %. With one pass for the likeliest drafts
  they gain 8 %.
- **Prompts read without the drafter.** A target cache hit alone used to leave
  the Qwen GGUF NextN head without the prompt, reducing acceptance. Plain prefill
  now [saves the missing rows](QWEN-GGUF-RUNTIME.md) when the host budget allows.
  The first drafting request replays them and saves a checkpoint. Measure that
  first hit separately from later hits, and clear the cache between comparisons.
