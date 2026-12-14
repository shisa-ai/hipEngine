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

- [x] Record the `3914dc996` runtime baseline. The run started clean. At report time the checklist commit `e5e474e25` and three test edits were present. No runtime or benchmark code changed.

`python scripts/inkling2_decode_bench.py MODEL --backend hip_gfx1100 --execution-profile production --max-sequence-length 33024 --prompt-tokens 47 575 2057 8192 16384 32768 --output-tokens 128 --warmup 1 --reps 3` on epyc’s W7900 used packed HIP with FP32 KV. All three runs at each depth gave identical IDs. These are local controls, not paired HTTP measurements.

| Prompt | First text, median s (range) | Decode, median tok/s (range) | Replays per step |
| ---: | ---: | ---: | ---: |
| 47 | 0.1180 (0.1174–0.1181) | 56.0762 (56.0258–56.2340) | 0.992 |
| 575 | 0.3620 (0.3611–0.3629) | 52.4554 (52.3810–52.4950) | 0.992 |
| 2,057 | 1.3761 (1.3677–1.3776) | 49.7927 (49.6907–50.0643) | 0.992 |
| 8,192 | 5.9126 (5.8942–5.9211) | 44.2394 (44.1814–44.3268) | 0.000 |
| 16,384 | 13.7733 (13.7451–13.7873) | 37.8758 (37.8534–37.9116) | 0.000 |
| 32,768 | 35.4157 (35.3955–35.4677) | 25.7128 (25.6768–25.7566) | 0.000 |

- [x] Compute query and relative scaling from the live position. The fused kernel reads the zero-based KV header and adds one. Separate preparation still uses the captured scalar and retires at the floor.
- [x] Verify eager parity, graph reuse, isolation, fallbacks and throughput. With 8,171 and 9,157 prompt tokens, all 40 logit rows per request matched eager execution bit for bit, including 39 replays each. The W7900 trace covered 1,152 fused preparation launches at 2,057, 8,160 and 8,192 tokens. At 8,192 tokens, six paired production streams with 128 greedy outputs matched baseline IDs. Median paired throughput rose 2.66% with eager first and 3.09% with replay first.

## B. Fuse attention for single-token decode

- [x] [Fused lag-table decode](../../worklog/entries/20261214T090217.345989Z-lhl-inkling2-mini-16b5da.md) emits one partial per head and 64 keys. The merge counts the sink once and applies the gate. Float64 and both production gates passed.
- [x] Test `KVLiveSpans` with masked, wrapped and partial windows. Public generation selects the fused route for aligned 128-wide heads with 16 relative channels at 513 or more live slots. Other shapes retain the primitive fallback.
- [x] At 8,192 tokens, attention fell from 4.701 to 3.442 ms/token. Median paired decode throughput improved by 3.65%, 5.64% and 6.48% at 575, 2,057 and 8,192 tokens. At 47 tokens both arms used the original kernel.

## C. Evaluate native FP16 KV

- [x] Test vectorized FP16 key reads, coalesced value reads and writes, and deferred vector packing with FP32 accumulation. The experimental half-width journal passed wrap, partial acceptance, rollback, exact replay and float64 checks. Keep production KV in FP32.
- [x] Compare [both storage experiments](../../benchmarks/EXPERIMENTS.md). On epyc’s W7900, `forced.py MODEL` scored the four English and Japanese retrieval prompts (7,279–15,897 tokens) with production mainline UD-Q4_K_M. All three paths retrieved 16/16 answers and agreed on all 91 forced top tokens. Native FP16 slowed prefill. Deferred conversion retained the FP32 allocation plus scratch and improved 32K decode by 3.49% after grid reordering. Revisit for longer generations or a design that releases the original storage.

## D. Share grouped-query work

- [x] [Schedule grouped query heads together](../../worklog/entries/20261214T104504.583623Z-lhl-inkling2-mini-54f608.md) on the same 64 slots for banks larger than 1,024 slots. At 32K, FP32 decode rose from 19.884 to 41.186 tok/s with identical output IDs.
- [x] Compare both grid orders for the parallel 64-slot partials and gated merge. The integrated change won all four pairs at each of 8K, 16K and 32K. Median paired changes at 47, 575 and 2,057 stayed within 0.1%.

## E. Improve long prefill

- [x] Profile prefill separately from decode. On epyc’s W7900, `rocprofv3 --kernel-trace --marker-trace` around production `prefill_block` calls for the 32K mainline UD-Q4_K_M prompt showed `inkling2_target_attention_waves` growing from 174.54 ms at offset 1,024 to 1,056.79 ms at offset 31,744. It accounted for 69.91% of summed kernel time in the final 1,024-token block. The largest expert kernel took 215.92 ms there.
- [x] [Group adjacent rows by KV head](../../worklog/entries/20261214T112249.573944Z-lhl-inkling2-mini-7a024d.md). Median paired prefill time fell 2.51% at 32K and 1.07% at 16,397. All eight output IDs matched across 20 pairs, including partial chunks at 575, 2,057 and 16,397 tokens.

## F. Validate and compare

- [ ] Run targeted GPU tests, shared regressions, `scripts/inkling2_profile_gate.py` and `scripts/quality_gate.py`. Confirm public serving dispatch.
- [ ] Compare 47 and 575 prompt tokens with llama.cpp, checking the short-context advantage.
- [ ] Compare 2,057 and 8,192 prompt tokens, including the scaling boundary.
- [ ] Compare 16,384 and 32,768 prompt tokens. Record remaining gaps and next actions.
- [ ] Document retained routes, update relevant references, check docs and commit validated units.
