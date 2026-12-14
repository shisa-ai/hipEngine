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

- [x] The targeted GPU tests passed. On clean `cc13b310d`, 29,577 unit tests passed, 117 skipped. `scripts/inkling2_profile_gate.py` passed all six checks, including 25 public requests. `scripts/quality_gate.py` passed on 4,030 gold tokens with 16/16 retrieval answers. HTTP reported packed HIP, FP32 KV and speculation off.
- [x] At 47 and 575 tokens, hipEngine won all four decode pairs per depth.
- [x] At 2,057 and across the 8,192 scaling boundary, hipEngine won all four decode pairs per depth.
- [x] At 16,384 and 32,768, llama.cpp won all four decode pairs per depth. See the remaining gaps below.
- [x] Record the retained routes in `docs/KERNELS.md` and the measured results in `benchmarks/README.md`. The [handoff](../../worklog/entries/20261214T122733.455557Z-lhl-inkling2-mini-e68385.md) links the validation record and next experiments.

### Paired HTTP results on epyc, 2026-12-14

Production hipEngine `cc13b310d` used FP32 KV. llama.cpp HIP `e1d0e16` used FP16 KV with all 49 layers on the GPU. Both served the same mainline UD-Q4_K_M file with a 33,024-token context. The local `http_pair.py` driver sent the same prompt IDs to both engines and checked server token counts. Each depth had one warmup and four measured pairs in alternating order. Decode covers 127 token intervals from first text to stream close. Times are seconds. Rates and times are medians. The percentage is the median of paired decode differences relative to llama.cpp.

| Prompt | Decode tok/s, hipEngine / llama.cpp | Difference | First text, hipEngine / llama.cpp | Total, hipEngine / llama.cpp | First differing ID index |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 47 | 54.66 / 50.33 | +8.55% | 0.1228 / 0.1526 | 2.4459 / 2.6758 | 84 |
| 575 | 53.05 / 50.04 | +6.00% | 0.3779 / 0.5187 | 2.7723 / 3.0576 | 105 |
| 2,057 | 51.65 / 49.05 | +5.29% | 1.4056 / 1.5246 | 3.8653 / 4.1121 | identical |
| 8,171 | 49.03 / 47.94 | +2.26% | 5.9775 / 5.9709 | 8.5659 / 8.6201 | identical |
| 8,192 | 49.03 / 48.01 | +2.12% | 5.9963 / 6.0034 | 8.5879 / 8.6490 | 32 |
| 8,193 | 49.14 / 47.99 | +2.46% | 6.0236 / 5.9918 | 8.6061 / 8.6410 | 31 |
| 16,384 | 46.06 / 46.77 | −1.33% | 13.7655 / 12.9621 | 16.5228 / 15.6808 | identical |
| 32,768 | 41.12 / 44.30 | −7.20% | 34.6170 / 32.5687 | 37.7071 / 35.4355 | 0 |

Each engine repeated its own 128 output IDs at every depth. The last column uses zero-based indices. Where IDs diverged, the engines decoded different continuations. These timings do not establish equal answer quality. See the [commands, ranges and quality checks](../../benchmarks/results/2026-12-14-w7900-inkling2-long-context.json).

At 32K, first-text latency accounted for about 90% of the total-time gap in this HTTP comparison, which predates tiled prefill.

## G. Share KV tiles across prefill rows

- [x] Keep `block_table_wmma` in production and fast. On epyc’s W7900, [three alternating production stream pairs per depth](../../worklog/entries/20261214T164802.448095Z-lhl-inkling2-mini-803d25.md) cut median prefill by 23.19% at 8K and 41.92% at 32K. `rocprofv3` recorded 240 `inkling2_prefill_wmma` launches across five 1,024-row blocks. Decode and FP32 cache storage did not change.
- [x] On clean `a3acb148d`, `scripts/quality_gate.py --model MODEL --backend hip_gfx1100 --output REPORT` passed. Mean production minus strict negative log likelihood was −0.000170 nats/token over 4,030 tokens. Both retrieved 16/16 answers. Three production repeats were deterministic and finite. All 79 GPU attention tests passed, including float64 comparisons, wrap and evictions.
- [x] `scripts/inkling2_profile_gate.py MODEL --backend hip_gfx1100 --candidate production --json REPORT` exited nonzero only because long-context median KL was 0.001027 versus 0.001. [Current policy](../EXECUTION-PROFILES.md) treats divergence from strict as diagnostic. Control, isolation, repeatability, all 25 public requests and task quality passed. The unit run had five failures also reproduced on `86f1cc910` (Gemma staging and Llama context sizing); HIP reported zero free bytes.

Repeat the HTTP comparison before drawing a new conclusion about llama.cpp. For decode, compare sharing values within a workgroup against the current grid order.
