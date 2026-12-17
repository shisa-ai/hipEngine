---
status: current
owns: Inkling 2 Mini Strix Halo paired search results, execution costs and replication recommendation.
---
# Inkling 2 Mini: paired search on Strix Halo

**In the Astra pair, the fidelity-checked search (B) delivered 8.96% lower decode time than
control (A) at 47 tokens and finished 30.85 active minutes earlier.** Both
passed independent verification. A spent substantially more time running model-quality checks, and each
method had just one worker. This comparison cannot isolate the effect of
checking proxy rankings.

[Protocol](campaigns/DUODISCOVER.md) · [Commands, hashes and measurement ranges](../benchmarks/results/2026-12-16-gfx1151-inkling2-duodiscover.json)

## Historical branches

Each branch preserves the worker's original commits from the same isolated
[base snapshot](https://github.com/shisa-ai/hipEngine/tree/30a296427a9ad89fb6ac6ab574816fd37bd74ce4).
Follow the branch link to browse the code or the commit link to see the changes
from that snapshot. Compare against the snapshot, not `main`: the workers
started with a separate Git history.

| Search | A: control | B: DUODISCOVER |
|---|---|---|
| Astra | [Branch](https://github.com/shisa-ai/hipEngine/tree/duodiscover/inkling2-mini/astra/control) · [1739418c](https://github.com/shisa-ai/hipEngine/compare/30a296427...1739418c42138531685c5001cbc865efc1415353) | [Branch](https://github.com/shisa-ai/hipEngine/tree/duodiscover/inkling2-mini/astra/duodiscover) · [141403c3](https://github.com/shisa-ai/hipEngine/compare/30a296427...141403c345a9c6cedf0438c0d9a0e0b6fabf87fc) |
| DeepSeek 1214 | [Branch](https://github.com/shisa-ai/hipEngine/tree/duodiscover/inkling2-mini/deepseek-1214/control) · [dd6a0aa6](https://github.com/shisa-ai/hipEngine/compare/30a296427...dd6a0aa6c5645ca7324dcac5f72d09f8c45a649f) | [Branch](https://github.com/shisa-ai/hipEngine/tree/duodiscover/inkling2-mini/deepseek-1214/duodiscover) · [462af742](https://github.com/shisa-ai/hipEngine/compare/30a296427...462af742df9f61b741af1b90805976a253802ea8) |

**What landed on `main`:** Astra B, then individually tested changes from
both DeepSeek branches. The [consolidated implementation](https://github.com/shisa-ai/hipEngine/compare/b05854022...1f86b75905c3d792d3ac98e7a27495ddfcb1140c)
reproduced Astra's output IDs on all standard and held-out prompts on Strix
Halo. The [consolidation report](../worklog/entries/20261217T033229.529942Z-lhl-inkling2-consolidation-f1a806.md)
covers the fresh native and HTTP comparisons. These results are separate
from the search scores below. W7900 hardware verification of the consolidated
changes remains outstanding.

## Independent replay

On `gfx1151`, Radeon 8060S, HIP 7.15.26333, we rebuilt the common snapshot
`30a296427`, A `1739418c` and B `141403c3` in clean native clones. The source
snapshot came from `172205187`. Each of the six orderings ran once, with one
warmup and one measured request per depth per build. The table shows median
production decode milliseconds per token. Percentages are medians of paired
time savings, with the range across blocks.

| Prompt | Base | A | B | B vs A |
|---:|---:|---:|---:|---:|
| 47 | 31.784 | 27.941 | 25.431 | 8.96% (8.94–9.18) |
| 575 | 32.807 | 28.970 | 25.688 | 11.26% (11.06–11.48) |
| 2057 | 35.440 | 31.613 | 27.182 | 13.97% (13.54–14.36) |
| 8192 | 36.290 | 32.452 | 28.062 | 13.52% (13.03–13.70) |
| 16384 | 37.646 | 33.796 | 29.396 | 13.01% (12.79–13.20) |
| 32768 | 40.398 | 36.582 | 32.167 | 12.05% (11.90–12.39) |

At 47, A saved 12.09% over base and B saved 20.02%. Both beat the 2% minimum
and 0.91% native repeat range. Sandbox and native calibration medians differed
by 0.065%. At 1023, 15360 and 31744 tokens on unseen English and Japanese
prompts, B saved 12.06–14.62% over A. No median first-text regression against
base exceeded 0.25%. All three builds reproduced the same output IDs for each
input. Both finalists used packed HIP with no strict fallback. Both passed
all five model checks over 4030 gold tokens and retrieved 16/16 answers.
Focused benchmark and GPU tests: A 105 passed, B 116 passed, 18 skipped each.
A also reproduced five broader unit failures on the exported base with missing
AOTriton binary content. W7900 was not rerun.

## Fresh HTTP comparisons

Each finalist ran separately against llama.cpp HIP `e1d0e16` on the same
UD-Q4_K_M file. One greedy stream, 33024 context, 128 output tokens, no
speculation or prompt reuse. After warmup, four alternating pairs measured
127 intervals from first text to close. Median tokens/s below, with each
finalist's own comparator. Gains use paired rates.

| Prompt | A / llama.cpp | B / llama.cpp | B gain |
|---:|---:|---:|---:|
| 47 | 35.73 / 39.17 | 39.35 / 39.11 | 0.60% |
| 575 | 34.90 / 38.17 | 38.95 / 38.16 | 2.05% |
| 2057 | 31.73 / 33.52 | 36.93 / 33.52 | 10.19% |
| 8192 | 30.79 / 30.91 | 35.62 / 30.87 | 15.38% |
| 16384 | 29.57 / 26.44 | 34.03 / 26.42 | 28.82% |
| 32768 | 27.34 / 20.43 | 31.08 / 20.43 | 52.11% |

B won all 24 pairs. Treat 47 as parity rather than a substantial lead. At
32K, total time was 48.20 vs 92.13 seconds. Each engine repeated its own
outputs. Cross-engine IDs matched only at 8192, so this does not establish
quality equivalence to llama.cpp.

## Search progress and costs

Both persistent Jouzu sessions used `office-pool/gpt-6.3-astra` medium.
Exclusive windows included retries, compilation and safe handoff overruns.
The checkpoints count only observations available before the active-time cut.

| Observation | Control | Fidelity-checked |
|---|---:|---:|
| 1 h, provisional 47-token time saved | 6.23% | 15.65% |
| 2 h, committed and quality checked | 9.34% | 15.65% |
| First performance commit, active minutes | 71.04 | 98.67 |
| Final active minutes, carried forward at 4 h | 233.80 | 202.95 |
| Successful model gate runs / minutes | 4 / 124.13 | 2 / 60.40 |
| Saved two-depth / six-depth runs | 41 / 6 | 38 / 7 |
| Tool completions | 448 | 813 |
| Reported tokens including cache reads | 49,286,849 | 49,907,074 |
| Output tokens | 60,190 | 87,458 |

A's matrix completed after the first cutoff. B's first quality run timed out
and its retry passed. Both finished before four hours. A committed earlier
but exhausted its search below parity. B spent less active time, not fewer
tokens. Gate time alone differed by more than the elapsed advantage. Both
had a gate timeout. Build time, provider wait, monetary cost and distinct
correct candidates per hour cannot be reliably separated from these traces.
File counts include controls and repeats, not unique candidates.

Both optimized NVFP4 and Q5_K experts. B also grouped five Q8 projections,
fused router selection with gathers and changed attention and controller work.
The alternatives overlap, so `b05854022` adopted B without stacking A. Its runtime, tests and scripts match B byte for byte.

B logged 59 replay rows across 17 sweeps. Their coarse timers totaled 42 s,
about 2% per row of a median 35 s successful two-depth check, excluding setup. At
47 tokens, `k1` ranked 17 resolved pairs from seven states correctly. `n1`
had reversals but passed (eight states, 21 pairs, τ 0.81, p 0.013).
`q1` did not validate (six states, τ 0.64, p 0.117). For example, the
router proxy preferred unroll 16 but the sampled unroll 4 was slightly faster
end to end. This was below the decision threshold. Two controller variants
passed local checks but failed production with nonfinite logits. These cases
justify full checks, not a claim that proxy validation caused the win.
Missed winners among unevaluated variants and net proxy payback are unknown.

## Reproduction and follow-up

Private files on the desktop under `~/duo-1215/`: `frozen` pins inputs and
prompts, `windows.jsonl` and each arm's compressed RPC events preserve timing,
`replay.py` runs fresh clones, and `replay/{N,A,B}` contains samples. Native
commands use `scripts/inkling2_decode_bench.py` with `--reps 1` per block;
the separate 32K guard uses three repetitions. Held-out runs substitute the
recorded seed before tokenization. HTTP used `http_pair.py` and the server
commands in the artifact. Peak memory was not sampled. Raw sessions stay private.

## DeepSeek 1214 replication, 2026-12-17

**Neither finalist qualified.** At 575 tokens median first text went from
717.3 ms to 732.9 ms for control (+2.18%) and 742.4 ms for B (+3.50%). Both
exceeded the 2% limit. The median of paired changes was smaller for A
(+1.87%). We use the ratio of medians for the guard and report both rather
than switch estimators. Neither branch replaced Astra `b05854022` wholesale.

Same gfx1151, GGUF, production commands and six orders as above. Fresh
isolated persistent Jouzu sessions used `office-pool/local/deepseek-v4.1-flash`
(1214 per lead, undated API alias), `xhigh`, opening ABBA. Private record:
`~/duo-ds1214/`, `replay.py`, `report.py`, `replay/{N,A,B}`. Base `30a29642`,
A `dd6a0aa6`, B `462af742`. Native medians in ms/token, paired time savings
for B relative to A, and four measured HTTP pairs per depth per finalist
(hipEngine / llama.cpp, tokens/s). These are diagnostic, not promotion results.

| Prompt | Base | A | B | B saving %, median (range) | HTTP A | HTTP B |
|---:|---:|---:|---:|---:|---:|---:|
| 47 | 31.783 | 24.890 | 24.552 | 1.39 (1.10 to 1.48) | 40.13 / 39.09 | 40.72 / 39.13 |
| 575 | 32.853 | 26.003 | 25.976 | 0.08 (−0.30 to 0.25) | 39.18 / 38.10 | 39.26 / 38.15 |
| 2057 | 35.480 | 27.084 | 28.315 | −4.53 (−4.92 to −4.29) | 37.07 / 33.54 | 35.46 / 33.54 |
| 8192 | 36.301 | 27.904 | 29.199 | −4.53 (−4.97 to −3.61) | 35.78 / 30.89 | 34.21 / 30.88 |
| 16384 | 37.634 | 29.248 | 30.522 | −4.42 (−4.50 to −3.85) | 34.19 / 26.39 | 32.72 / 26.39 |
| 32768 | 40.412 | 31.943 | 33.278 | −4.18 (−4.53 to −3.85) | 31.24 / 20.43 | 30.02 / 20.43 |

Both beat llama.cpp on decode in every HTTP pair. Native output hashes matched
across all three builds, including both held-out seeds at 1023, 15360 and
31744 tokens. All held-out medians passed. Both model gates passed (4030 gold
tokens, ΔNLL about −0.000097, retrieval 16/16). Focused tests passed/skipped:
A 162/33, B 185/18. B's advantage fell short of 2% at both short depths and
was 7.57 and 11.18 percentage points below Astra's respectively. This is not
a model-tier estimate.

| Search evidence | A | B |
|---|---:|---:|
| Best observed 47 ms/token by 1 h, provisional | 25.528 | 24.542 |
| By 2 h, provisional | 24.805 | 24.542 |
| Final active minutes, carried forward at 4 h | 213.45 | 128.23 |
| Quality minutes | 60.25 | 30.19 |
| Provider minutes to first response / full stream, summed | 13.14 / 72.95 | 7.08 / 42.06 |
| Session tokens including cache reads | 178,907,204 | 97,458,577 |
| Output tokens | 894,462 | 466,348 |
| Result JSON files, including repeats and controls | 110 | 31 |

Checkpoint minima use file completion within active windows, not verified
snapshots. Neither delivered a confirmed eligible gain. B finished 85.22
minutes sooner (39.92%). A changed its nomination and ran a second gate under
the same rule, and saw three HTTP 503 responses. Provider times overlap work.
Build and screening costs, unique correct candidates per hour, failed variants
and monetary cost are unknown. B used direct production evaluations but left
no auditable matched ranking series or seeded reject sample. Proxy cost,
reversals, missed winners and payback are unknown. Keep the adopted
[search method](OPTIMIZATION.md), but do not attribute the time saving to
proxy validation.
