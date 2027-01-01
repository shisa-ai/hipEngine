# Qwen4-35B-A3B on hipEngine and Gufo, 2026-12-31

Radeon 8060S (gfx1151), Qwen4-35B-A3B UD-Q4_K_XL, the same prompts for both engines over HTTP, greedy, thinking off,
answers of up to 192 tokens, eight slots of 16,384 tokens. A cell lasts 12 s with 1 and 4 requests and 24 s with 8:
`load_bench.py` takes at least 3 s per request, whatever `--seconds` says, and `cells.json` has the measured time of
each. The engines ran in turns, one at a time.
hipEngine at `5f3ac01ce` and at `0e8957d6c`, Gufo's released container (its sources: `7906f0e`). Medians of two rounds
for `5f3ac01ce` and the Gufo columns beside it, of three for `0e8957d6c`. `default` drafts when its rule says so, with
the DFlash2 head in Q8_0. Gufo's DFlash2 head is Q4_K_M, the only format it takes. With the same file
hipEngine is [0 to 2% slower](../../experiments/2026-12-31-qwen4-dflash2-drafter-format-T5cPKm9I7NQ2.md) than with Q8_0, so the heads do not explain the gap. No answer was empty. Every cell is in `cells.json`.

| Text, requests at once | tok/s: default at 0e8957d6c | default | no drafts | Gufo DFlash2 | Gufo no drafts | first token, s: default at 0e8957d6c | default | no drafts | Gufo DFlash2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose, 1 | 73 | 83 | 62 | 102 | 68 | 0.11 | 0.11 | 0.12 | 0.09 |
| prose, 4 | 123 | 132 | 135 | 167 | 144 | 0.31 | 0.33 | 0.23 | 0.12 |
| prose, 8 | 166 | 175 | 180 | 213 | 196 | 0.31 | 0.39 | 0.30 | 0.14 |
| code, 1 | 103 | 120 | 62 | 136 | 67 | 0.11 | 0.11 | 0.13 | 0.09 |
| code, 4 | 155 | 177 | 132 | 233 | 145 | 0.46 | 0.39 | 0.23 | 0.12 |
| code, 8 | 198 | 224 | 180 | 279 | 197 | 0.75 | 0.79 | 0.30 | 0.15 |
| edit, 1 | 155 | 176 | 57 | 221 | 62 | 0.42 | 0.40 | 0.40 | 0.26 |
| edit, 4 | 178 | 214 | 111 | 250 | 127 | 1.51 | 1.42 | 0.45 | 0.44 |
| edit, 8 | 217 | 230 | 145 | 271 | 166 | 2.87 | 2.40 | 0.57 | 0.58 |
| mixed, 1 | 80 | 96 | 53 | 113 | 61 | 0.26 | 0.40 | 0.27 | 0.18 |
| mixed, 4 | 117 | 126 | 80 | 152 | 109 | 0.66 | 0.68 | 0.57 | 0.26 |
| mixed, 8 | 116 | 115 | 105 | 170 | 131 | 0.80 | 1.59 | 0.81 | 0.51 |

What it says:

- With drafts hipEngine reaches 68 to 88% of Gufo's speed. In the same comparison `0e8957d6c` reached 66 to 80%.
- Prose at 4 and 8 requests is 2 to 3% slower with `default` than without drafts.
- Drafts delay the first token when several requests run: 2.4 s against 0.57 for eight edits, 1.6 against 0.8 for
  eight mixed requests. Mixed text at eight requests gained nothing in speed, and its first token came later than at
  `0e8957d6c` (1.6 s against 0.8).
- The cells of mixed text vary most: 101 and 130 tok/s for `default` at eight requests, 68 and 92 without drafts at four.

What drafts bring each engine, tok/s at `5f3ac01ce`:

| Text, requests at once | hipEngine: no drafts | hipEngine: drafts | hipEngine: gain | Gufo: no drafts | Gufo: drafts | Gufo: gain | hipEngine / Gufo: no drafts | hipEngine / Gufo: drafts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose, 1 | 62 | 83 | +35% | 68 | 102 | +51% | 91% | 81% |
| prose, 4 | 135 | 132 | -2% | 144 | 167 | +16% | 94% | 79% |
| prose, 8 | 180 | 175 | -3% | 196 | 213 | +9% | 92% | 82% |
| code, 1 | 62 | 120 | +93% | 67 | 136 | +104% | 93% | 88% |
| code, 4 | 132 | 177 | +34% | 145 | 233 | +60% | 91% | 76% |
| code, 8 | 180 | 224 | +24% | 197 | 279 | +42% | 91% | 80% |
| edit, 1 | 57 | 176 | +211% | 62 | 221 | +256% | 91% | 79% |
| edit, 4 | 111 | 214 | +92% | 127 | 250 | +97% | 88% | 86% |
| edit, 8 | 145 | 230 | +59% | 166 | 271 | +63% | 87% | 85% |
| mixed, 1 | 53 | 96 | +82% | 61 | 113 | +85% | 87% | 85% |
| mixed, 4 | 80 | 126 | +58% | 109 | 152 | +39% | 74% | 83% |
| mixed, 8 | 105 | 115 | +10% | 131 | 170 | +30% | 80% | 68% |

- Without drafts hipEngine reaches 87 to 94% of Gufo's speed, but 74 and 80% on mixed text at 4 and 8 requests.
- Drafts bring both engines about the same for edits. For code at 4 and 8 requests they bring Gufo 60 and 42% and
  hipEngine 34 and 24%, and for prose there Gufo gains 16 and 9% where hipEngine loses 2 and 3%.
- So edits lack plain speed, code and prose lack gain from drafts, and mixed text at 8 requests lacks both.

```bash
python3 scripts/drafting_gain.py benchmarks/results/2026-12-31-qwen4-35b-gufo-matrix/cells.json --state 5f3ac01ce \
  --engine hipEngine=default/plain --engine Gufo=gufo-dflash2/gufo-off
```

Where a round goes with four code requests, at `ef13c811f` with the same text model and each engine's own head:

| Mean per round | hipEngine | Gufo |
| --- | ---: | ---: |
| Neural draft: forward pass and choice of tokens, ms | 7.0 | 2.4 |
| Draft-state catch-up, ms | 1.6 to 1.9 | 0.4 |
| Physical draft rows | 32 | not visible in the trace |
| Candidates offered, all requests | 27.6 | not reported |
| Candidates checked per request | 3.7 to 3.8 | 3.2 |
| Accepted per request | 2.4 to 2.5 | 2.5 |
| Useful tokens per request | 3.4 to 3.5 | 3.5 |
| Target check, ms | 56 at 19 rows | 43 to 47 at about 17 rows |
| Host and synchronization, ms | 1 to 2 | 2 to 2.5 |
| Whole round, ms | 66 | 46 to 54 |
| Useful tokens per ms, all requests | 0.20 to 0.21 | 0.26 to 0.30 |

- The drafts are equally good in both engines. hipEngine loses time, 6 ms in the drafter and about 10 in the check.
- Drafting for each request alone instead of together accepts the same (2.54 and 2.52 per request). The chance that our
  drafter gives its drafts is too high, 0.87 against 0.80 for the first and 0.60 against 0.43 for the seventh. Correcting
  it would check three rows less and gain at most 1%, by a replay of the logged rounds.
- Ours are 300 steady rounds of the load benchmark, timed on the host, with stages that end in a readback. Gufo's times are
  read from three rounds of a kernel trace, which slows it, and its counts from its usage report: a request takes
  `191 - accepted` rounds for 192 tokens, as `draft_rounds` leaves out rounds without drafts.

One cell again:

```bash
python3 scripts/load_bench.py --kinds edit --requests 8 --seconds 12 --output edit8.json --url http://127.0.0.1:18301 \
  --start "python3 -m hipengine.cli serve --model MODEL_DIR --port 18301 --max-active-requests 8 --max-context-tokens 16384" \
  --arm 'default={"chat_template_kwargs":{"enable_thinking":false}}' \
  --arm 'plain={"speculative_mtp":false,"chat_template_kwargs":{"enable_thinking":false}}'
```
