# Hy4 hair-trigger prompts: round-off controls

Date: 2026-11-26.

Status: evidence for the hair-trigger rule in
[`EXECUTION-PROFILES.md`](../EXECUTION-PROFILES.md) §6.1 (owner decision
2026-11-26: a hair-trigger prompt is adjudicated by the top-1 floors and by the
KL limits on the other prompts, not by the fixed KL limits on itself).

## Method

Reference and controls run on the same host (Radeon 8060S, gfx1151), the same
Nace Hy4 Flash Q4_K_M shards and the ten 512-token bench prompts, through
`Hy4DeviceSession` with teacher forcing. A control is the reference rerun with
one float32 ulp added to one embedded element of one prompt chunk; five seeds
at different (chunk, row, stream, column) positions, each verified to be
exactly one ulp. The reference is the exact-arithmetic dispatch of the tree
at the time (scalar tiles for every projection); each candidate is a later
default measured against that reference on the same teacher chain.

Teacher-forced KL is KL(reference ‖ candidate) over the full vocabulary per
row. The short-suite limits are mean `1e-3`, p95 `5e-3`, p99 `2e-2`, max
`5e-2`; the top-1 floors are `99%` overall and `97%` per category.

## The controls

`mixed_ja_en_review` is a hair-trigger prompt: one ulp on the reference fails
the fixed limits on it.

| One-ulp control | 33 rows: mean / max KL | 64 rows: mean / max KL | 64 rows: top-1 flips |
| --- | ---: | ---: | --- |
| ulp1: chunk 0, row 0, stream 0, column 0 | `4.53e-2` / `7.28e-1` | `3.36e-2` / `7.28e-1` | row 35 |
| ulp2: chunk 0, row 100, stream 1, column 1234 | `5e-12` / `6e-11` | `5e-12` / `2e-11` | none |
| ulp3: chunk 0, row 255, stream 2, column 2000 | `1e-11` / `1e-10` | `8e-12` / `1e-10` | none |
| ulp4: chunk 0, row 37, stream 3, column 511 | bit-identical | bit-identical | none |
| ulp5: chunk 1, row 0, stream 0, column 1024 | `2.6e-7` / `2.8e-6` | `1.5e-7` / `2.8e-6` | none |

Four of the five controls are absorbed (near zero or bit-identical through
all 42 layers); one triggers a cascade. On the other three prompts of the
first probe the controls that change anything land on the same discrete event
as the candidate: on `code_merge_intervals` and `general_en_plan` a one-ulp
control and the dense int8 candidate each differ from the reference by the
same logits (0.87 and 2.44) and from each other by `1e-4` to `6e-4`; on
`general_ja_explain` the controls exceed the candidate by 32x.

The reference's own choices on the trigger rows are near-ties: at row 34 its
top two tokens sit at 47% and 44%, at row 35 at 8.6% and 5.4%.

## Candidates on the hair-trigger prompt

| Candidate default | Probe | Mean / max KL on `mixed_ja_en_review` | Top-1 flips there | Other nine prompts |
| --- | --- | ---: | --- | --- |
| Dense int8 WMMA (`9936c6ec4`) | 640 rows, 10 prompts | `3.19e-2` / `4.28e-1` | 2 (rows 34, 35) | every KL limit met, greedy chain identical |
| Grouped experts (`e980b7731`) | 640 rows, 10 prompts | `4.60e-2` / `1.02` | 1 (row 34) | every KL limit met, greedy chain identical |
| Grouped per-head (`7bfce7567`) | 640 rows, 10 prompts | `7.21e-2` / `1.97` | 2 (rows 35, 57) | every KL limit met, greedy chain identical |

Each row is measured against the reference of its own unit (the dispatch the
unit replaced), with the earlier defaults active. The other nine prompts are
the remaining bench prompts: per-prompt mean KL at most `4.3e-4`, max at most
`2.5e-2`, no top-1 flip.

Top-1 agreement over the complete row set, which is what the rule binds:

| Candidate | Overall | code (256 rows) | general_en (128) | general_ja (128) | mixed_ja_en (128) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense int8 WMMA | 99.84% | 100% | 100% | 100% | 98.4% |
| Grouped experts | 99.84% | 100% | 100% | 100% | 99.2% |
| Grouped per-head | 99.69% | 100% | 100% | 100% | 98.4% |

On the public-route p512 bench (3 repeats x 4 prompts, 33 outputs) all three
defaults reproduce the build they replaced token for token, including
`mixed_ja_en_review`, because the first flip lies beyond the 33 generated
tokens.

## What the evidence does not show

- The controls were run on four prompts at 33 rows and on one prompt at 64
  rows. The other nine bench prompts are not hair-trigger by the candidate
  evidence (every candidate meets the fixed limits there), but were not
  controlled directly.
- The grouped heads max KL (`1.97`) exceeds the largest control max (`0.73`).
  Under the rule the KL on this prompt is advisory; the per-head default is
  admitted on its floors (99.69% overall, 98.4% in the lowest category) and on
  the limits it meets elsewhere. That is recorded here as measured.
- A one-plane or two-plane variant was not admitted under this rule: the
  two-plane variants fail the KL limits on ordinary prompts (see the dense
  audit and the grouped-expert artifacts).

## Artifacts

- `benchmarks/results/2026-11-25-gfx1151-hy4-dense-default-audit.json`:
  controls at 33 and 64 rows, dense int8 probe, route-selection diff.
- `benchmarks/results/2026-11-26-gfx1151-hy4-grouped-expert-prefill.json`:
  grouped experts probe.
- `benchmarks/results/2026-11-26-gfx1151-hy4-grouped-head-prefill.json`:
  grouped per-head probe.
