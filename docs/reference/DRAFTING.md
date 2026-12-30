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
  tokens stood there before. The drafter does not run for them. After a match of
  24 tokens or more it copies up to the limit, otherwise at most four.
- **`ChainPolicy`** ends a chain by the product of the probabilities that the
  drafter gives its own drafts: below `draft_on` no further draft is made, and
  one that takes the product below `check` is not checked.

The target's own law selects every token, so neither changes what is sampled.

## What a drafter must offer

| For | It needs |
| --- | --- |
| Both | Room for the deepest check: the request's reserve, KV rows, captures and the declared `max_candidate_count` must hold `COPIED_DRAFTS + 1` rows. |
| Copies | A way to read accepted tokens that it did not draft, with **the target's** hidden rows of that check (`read_checked_tokens`). A drafter without state of its own needs nothing. |
| Copies | A call to `observe(accepted)` after every check of a copy. |
| Depth | The probability of its best token. `top_probability` takes it from the block maxima that the argmax leaves behind, without another pass over the vocabulary. |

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
- **`DraftPace`** remembers what the drafts of a request yield and cost. It is
  hopeful at first, and again after a while without drafts.
- **`worth_drafting`** decides in each pass, for all requests together, who runs its
  drafter: those with which the product of all speeds is the highest. Total tokens
  are not enough, as easy text then slows down the others. Requests that wait for
  their prompt to be read count as well.

[`qwen4_exp_request_drafts.py`](../../hipengine/generation/qwen4_exp_request_drafts.py)
puts them together for one request. Its `choose_drafters` first counts the rows that the
pass has left after one for every request. Nobody drafts for rows that are not there, and
requests with a fixed depth share or take turns. A request that goes without drafts takes
one row, which should cost what a plain step does. What it needs from a drafter beyond the table
above is `propose_likely`, which returns the drafts, their chances and what they cost.

A drafter with a large vocabulary should score only the common part of it while
the recent text stays there. The Qwen4 MTP head and Qwen4 DFlash2 score the first
98,304 of 248,320 tokens (`prepare_draft_vocabulary`).

Start with `ChainPolicy()` and tune it on prompts that are not in the report.
A check that costs little for each more row wants lower thresholds.

## Who has them

Speeds are on a Radeon 8060S (`gfx1151`). `gfx1100` runs the same code and has
not been measured with it.

| Route | Copies | Depth |
| --- | --- | --- |
| NemoChonk MTP | up to 7 | probability, up to 5; several requests share a pass of 8 rows |
| Qwen3.8-27B MTP | up to 7 | 3, extended to 5 by probability |
| Qwen3.6-35B-A3B MTP | up to 7 | 2 |
| Qwen4-35B, Qwen3.8 Flash-Next MTP | up to 7 | probability (0.6, 0.4), up to 5; several requests share a check of up to 16 rows |
| Qwen4-35B DFlash2 | up to 7 | selector's scores and the cost of a check on each GPU; several requests share a check of up to 16 rows |
| Qwen3.8-27B DFlash2 | up to 7 | selector's probability, at least 0.25; several requests share a check and its rows go to the likeliest drafts of all |
| Gemma 4 MTP | up to 7, also in packed requests | probability (0.7, 0.5), up to 5 |
| Muse Glimmer DFlash | up to 15 | adapts to acceptance |
| Laguna DFlash | up to 7 | 4 |
| Inkling DSpark | none: the target checks one row at a time, so a copy saves only the draft | fixed |
| PARO MTP | none: its session holds four checked rows, and its checks can already choose other tokens than single steps do, so deeper ones need a quality check first | fixed, up to 3 |

The measurements are in `benchmarks/experiments/2026-12-29-*`.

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
  faster without drafts, so a request that did not ask for them stops drafting there.
- **A second pass.** A pass can hold few rows. Three NemoChonk requests with three
  drafts each needed two, and lost 28 %. With one pass for the likeliest drafts
  they gain 8 %.
- **Prompts read without the drafter.** If a plain request reads a prompt first,
  a later drafting request reuses it, but its drafter has not read it and is
  accepted less. Do not start a benchmark with the plain arm.
