---
status: current
owns: Which local model is the strongest for coding and agent work on one Strix Halo machine: speed, eval scores, cost per task, and the tests still to run.
---
# Coding and agent models on one Strix Halo

Which model should run a coding agent on a single 128 GB Strix Halo machine?
This page collects our speed numbers and eval scores and is updated as tests
finish. Last update: 2026-12-31.

**So far there is no clear winner.** On short coding problems the models are
within a few points of each other. On short agent tasks NemoChonk Nano took the
least time per task, and Muse Glimmer 1.5 had the most accepted. Both sets are
too small or too easy to rank the models. Terminal-Bench 4.1 is the next test.

## The models

| Model | Format | Memory left for tools | Images | Reasoning levels |
| --- | --- | ---: | --- | --- |
| [NemoChonk Nano 95B-A7B](model-cards/MODEL-NEMOCHONK.md) | official W8 + MXFP4 | 50 GiB | yes | low, high, max |
| [NemoChonk Flash 422B-A24B](model-cards/MODEL-NEMOCHONK-FLASH.md) | ternary GGUF | 16 GiB | yes, with a separate file | low, high, max |
| [Hy4.1 Flash](model-cards/MODEL-HY4.1-FLASH.md) | official INT4 | 32 GiB | yes | off, high |
| [Muse Glimmer 1.5 30B](model-cards/MODEL-MUSE-GLIMMER-1.5.md) (baseline) | GGUF UD-Q4_K_XL | 104 GiB | yes | low to xhigh |
| [Qwen4-35B-A3B](model-cards/MODEL-QWEN4-35B-A3B.md) (baseline) | GGUF UD-Q4_K_XL | to measure | yes, with a separate file | off, low, high, xhigh |

"Memory left" was measured on the 125 GiB host while serving one request at a
time with room for 65,536 prompt tokens and 16,384 output tokens. Hy4.1 also
reads 127 GB of lookup tables from the SSD.

## Speed

Tokens per second for one request: prompt processing at 4,096 tokens, text
generation after a 512-token prompt. The drafter column uses other prompts, so
compare it only loosely with the column before it.

| Model | Prompt processing | Text generation | With drafter |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 2986.6 | 65.0 | 78.9 (MTP) |
| NemoChonk Nano | 2457.0 | 52.7 | 68.2 (MTP) |
| NemoChonk Flash | 630.3 | 16.1 | not measured here |
| Muse Glimmer 1.5 | 620.5 | 14.0 | 35.5 (DFlash2) |
| Hy4.1 Flash | 1144.0 | 19.0 | 37.5 (DFly) |

These are the rows of the [root README](../README.md); the
[benchmark report](../benchmarks/README.md) has the runs behind them. In agent
use, Hy4.1 drafts by default. So does Qwen4, also with sampling and tools, with
DFlash2 if its file is there: one code answer over HTTP ran at 115 tok/s
([measurement](../benchmarks/results/2026-12-31-gfx1151-qwen4-load/README.md)).
NemoChonk drafts by default only without sampling, and never where the server
enforces the form of a tool call. Glimmer drafts only without sampling, so an
agent that samples gets the plain 14 tok/s.

## Short coding problems: EvalPlus

HumanEval+ has 164 problems and MBPP+ has 378. One answer per problem, no
sampling. Differences of a few problems are noise.

| Model | HumanEval+, low | HumanEval+, high | MBPP+, low | Tokens written per problem (the three runs) |
| --- | ---: | ---: | ---: | --- |
| NemoChonk Flash | **156** | 154 | **305** | 670 / 1,213 / 463 |
| Muse Glimmer 1.5 | 154 | 154 | 297 | 444 / 2,007 / 454 |
| NemoChonk Nano | 153 | 155 | 289 | 502 / 1,407 / 570 |
| Hy4.1 Flash | 148 (off) | **156** | 294 (off) | 324 / 3,068 / 531 |
| Qwen4-35B-A3B | 144 | to run | running | 494 for the first |

Hy4.1 has no low level, so its "low" results are with reasoning off.

## Short agent tasks

Eight tasks from a private set: reading code, checking sources, planning and
two with images, each with a time limit. A separate reviewer model accepts or
rejects the answer. **One run per task**, so one task more or less means little.

| Model | Reasoning | Accepted | Text tasks only | Minutes per task | Turns per task | Read per task | From cache | Written per task |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 | low | **6 of 8** | **4 of 6** | 7.3 | 11 | 268K | 86% | 3.5K |
| NemoChonk Nano | low | 5 of 8 | 3 of 6 | **6.7** | 19 | 600K | 84% | 8.3K |
| NemoChonk Flash | low | no images | **4 of 6** | 9.3 | 17 | 500K | 88% | 5.4K |
| Hy4.1 Flash | high | 4 of 8 | 2 of 6 | 10.2 | 13 | 346K | 86% | 4.2K |

- One task each for Nano and Flash was repeated after we fixed a server fault
  that had affected it. Without those repeats, Nano has 4 of 8 and Flash 3 of 6.
- Two of the text tasks were not accepted for any model.
- Hy4.1's failures were mostly answers that ran out of time. Its only other
  setting is reasoning off, which we have not tried here.
- Flash has only the six text tasks, so its averages are not over the same set.

The [results file](../benchmarks/results/2026-12-26-gfx1151-model-evals.json)
has the counts for this section and the one before.

## Published scores

Measured by others on server hardware, at higher reasoning levels and mostly
with the original weights. They are not predictions for this machine.

| Model | Terminal-Bench 4.1 | Source |
| --- | ---: | --- |
| Muse Glimmer 1.5 (xhigh) | 34.9 | Artificial Analysis, in the [GGUF model card](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) |
| NemoChonk Nano (max) | 32.8 | Artificial Analysis, in the [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Qwen4-35B-A3B (xhigh) | 21.2 | the same two cards |
| NemoChonk Flash, Hy4.1 Flash | none found | |

For Flash's ternary file, [its authors](https://huggingface.co/TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF)
report an average 1.3 points below the original over six question sets. None of
the six is an agent test.

## What we test next

| Test | What it adds | State |
| --- | --- | --- |
| EvalPlus for Qwen4 | completes the baseline | running |
| Terminal-Bench 4.1, local subset | long, hard agent work with automatic checks | works here; model pilot next |
| Terminal-Bench 2.x, local subset | shorter tasks (about half allow 15 minutes), so speed counts | tasks downloaded |
| Short agent tasks, more runs | shows which differences are real | after Terminal-Bench |
| Larger agent suites with the harness on a second machine | more tasks than fit beside a large model | later |

### Terminal-Bench 4.1 plan

- **Tasks:** 14 of the 66. We take tasks without a GPU that need at most 8 GB,
  sort them by the authors' estimate of expert time, and keep the two shortest
  that work here in each of the seven categories. No model's results were used to choose them.
- **Agent:** [Jouzu](https://github.com/shisa-ai/jouzu) v0.3.1 from npm, the
  same copy for every run. It runs inside the task's container, calls tools and
  shortens its own history when the window fills up. Extra skills, extensions
  and project context files are switched off.
- **Same for every model:** reasoning high, a 262,144-token window, up to 32,768
  tokens written per turn, one task at a time, the official eight-hour limit, server defaults and
  each model's recommended sampling.
- **Recorded per task:** solved or not, minutes, turns, tokens read, share from
  the cache, tokens written, history shortenings, and the totals per solved task.
- **Internet:** the tasks allow it, and their solutions are public. A run that
  looks up the benchmark itself is marked and not counted.
- **Limits:** a subset with one attempt per task is our own comparison. It is
  not a Terminal-Bench score and cannot be set beside the published ones.
- **Checked on 2026-12-26:** we run each task's reference solution here first.
  One task (`protein-autointerp-disulfide`) was replaced by the next in its
  category, `roy-polymorph-cn`, because its reference solution downloads a file
  that is no longer online.
