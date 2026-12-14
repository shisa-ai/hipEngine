---
status: current
owns: Inkling 2 Mini long-context production optimization decisions and paired W7900 comparisons.
---
# Inkling 2 Mini long-context execution on W7900

Compare production hipEngine with llama.cpp HIP on epyc using the same mainline
UD-Q4_K_M, identical prompt IDs and 128 greedy output tokens. Disable prompt
reuse and drafting. Report time to first text separately from prefill. Alternate
engine order and record output divergence, KV storage, and the measured range.
Keep the [Strix Halo comparison](INKLING2-MINI-LOOM-OPTIMIZATION.md) separate.

A check means a validated change or a tested rejection with evidence in the
[experiment ledger](../../benchmarks/EXPERIMENTS.md). Mark blocked work `[~]`
with the condition that would unblock it. Follow the [operator and model
quality gates](../EXECUTION-PROFILES.md) and [optimization loop](../OPTIMIZATION.md).

## A. Keep graph replay past the scaling threshold

- [ ] Record the clean `3914dc996` baseline with `scripts/inkling2_decode_bench.py` at all six depths below.
- [ ] Compute query and relative scaling from the live position. Test below, at and past the floor, including a nonaligned crossing.
- [ ] Verify eager parity, actual graph reuse, isolation, fallbacks and long-context throughput.

## B. Fuse attention for single-token decode

- [ ] Combine scores, relative bias, softmax, sinks, values and output gating without a full score buffer. Check against float64.
- [ ] Use `KVLiveSpans`, preserve primitive fallbacks and validate masked, wrapped and partial windows through public dispatch.
- [ ] Compare kernel traces and end-to-end performance, including short contexts.

## C. Evaluate native FP16 KV

- [ ] Test vectorized native reads and writes with FP32 accumulation, including prefill, wrap and rollback.
- [ ] Measure allocation, decode, prefill and output quality. Report storage explicitly and preserve FP32 support.

## D. Share grouped-query work

- [ ] Measure reuse across query heads sharing a KV head.
- [ ] Measure parallel partial reduction and split scheduling across lengths.

## E. Improve long prefill

- [ ] Profile prompt processing separately from decode and identify the largest cost.
- [ ] Test the highest-impact changes against production and check nonaligned chunk boundaries.

## F. Validate and compare

- [ ] Run targeted GPU tests, shared regressions, `scripts/inkling2_profile_gate.py` and `scripts/quality_gate.py`. Confirm public serving dispatch.
- [ ] Compare 47 and 575 prompt tokens with llama.cpp, checking the short-context advantage.
- [ ] Compare 2,057 and 8,192 prompt tokens, including the scaling boundary.
- [ ] Compare 16,384 and 32,768 prompt tokens. Record remaining gaps and next actions.
- [ ] Document retained routes, update relevant references, check docs and commit validated units.
