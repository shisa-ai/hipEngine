# Qwen4-35B-A3B under load: v0.13.1 and now

[v0.13.1](v0.13.1.json) · [now](1cd290564.json), Radeon 8060S (`gfx1151`), Ryzen AI Max+ 395, TheRock 10.2.

`hipengine serve` with `UD-Q4_K_XL`, eight slots, 16,384 tokens of context and otherwise default settings. The model's
folder holds an MTP head and a DFlash2 drafter lies in a neighbouring one. v0.13.1 drafts with the head for one request
and not at all for several. The current version drafts with DFlash2 for any number.

[`scripts/load_bench.py`](../../../scripts/load_bench.py) with its fresh prompts: always so many requests in flight,
greedy, reasoning off, answers of up to 192 tokens, one window of 15 s or 3 s per request for each cell. Repeated cells
of the current version differed by up to 3%, once by 13%, and those with few long prompts by up to 10%.

Tokens per second of all requests together, v0.13.1 → now:

| Requests | Prose | Code | Edits | Mixed |
| --- | ---: | ---: | ---: | ---: |
| 1 | 56 → 82 | 74 → 115 | 90 → 192 | 45 → 93 |
| 4 | 68 → 134 | 70 → 193 | 60 → 245 | 36 → 112 |
| 8 | 72 → 176 | 73 → 231 | 63 → 252 | 36 → 136 |

Median time to the first token, in seconds:

| Requests | Prose | Code | Edits | Mixed |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.21 → 0.10 | 0.22 → 0.10 | 0.47 → 0.32 | 0.62 → 0.22 |
| 4 | 0.56 → 0.17 | 0.57 → 0.19 | 0.73 → 0.63 | 0.75 → 0.31 |
| 8 | 11.08 → 0.18 | 11.06 → 0.30 | 12.76 → 0.69 | 21.96 → 0.46 |

Longest pause within an answer, median of the answers, in seconds:

| Requests | Prose | Code | Edits | Mixed |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.04 → 0.07 | 0.04 → 0.04 | 0.04 → 0.07 | 0.05 → 0.04 |
| 4 | 0.13 → 0.14 | 0.13 → 0.16 | 0.21 → 0.43 | 0.72 → 0.43 |
| 8 | 0.13 → 0.15 | 0.13 → 0.24 | 0.21 → 0.48 | 0.78 → 0.50 |

v0.13.1 serves four Qwen4 requests at a time, so at eight half of them wait for a slot. Pauses during edits are longer
now, because a check of many drafts takes longer than a step and more prompts are read in between.
