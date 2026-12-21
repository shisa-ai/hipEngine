# Qwen3.6-35B-A3B ParoQuant W4 streaming on Radeon 8060S

Two candidates improved pooled decode by 4.39% and whole-call throughput by 2.14% on 18 natural prompts. Median first-token latency increased from 96 to 131 ms. MTP won on 14 prompts by median decode rate and 13 by median whole-call rate. Greedy outputs matched between modes on 11 prompts. These are throughput measurements, not an exact-output or quality claim.

| Prompts | Plain decode | MTP decode | Plain whole call | MTP whole call | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| All natural | 67.71 | 70.68 | 64.88 | 66.27 | 79.34% |
| Category suite | 67.60 | 69.16 | 64.81 | 65.00 | 76.04% |
| Heldouts | 67.84 | 72.68 | 64.95 | 67.91 | 83.73% |
| 512 repeated tokens | 64.68 | 78.88 | 57.06 | 62.81 | 100% |
| 1,024 repeated tokens | 62.93 | 75.13 | 49.95 | 51.29 | 100% |
| 4,096 repeated tokens | 65.40 | 60.25 | 31.18 | 24.38 | 100% |

Rates are total tokens divided by total seconds. The README uses the natural MTP decode rate, not the median of individual calls (71.47 tok/s). Its plain column uses a separate 512-input test with 128 decode steps. Here 128 outputs leave 127 steps, below the plain graph threshold. Whole-call timing includes prompt processing and iteration through the end of the stream. The length controls do not count toward the natural result. Even full draft acceptance did not offset the cost at 4K.

The checkpoint fingerprint and all 18 natural prompt hashes match October. The [one-candidate run](../2026-10-24-gfx1151-paro-mtp-retest/first.json) measured 64.32 tok/s and the [two-candidate run](../2026-10-24-gfx1151-paro-depth/first.json) measured 64.97. These are historical comparisons, not isolated changes to the engine or compiler.

## Reproduction

Run the [driver](mtp_matrix.py) from a clean `0ac51727e` checkout with `PYTHONPATH=.`, TheRock 10.2, `HIPENGINE_HIP_ARCH=gfx1151` and `HIPENGINE_COMPILER_VERSION_FILE` pointing to saved `hipcc --version` output. Use `--depth 2 --cases all --warmups 2 --repetitions 5 --tokens 128`. The [compact data](paired.json) includes the command, model fingerprint, timings in seconds, acceptance counts and output hashes. The driver emits full events and token IDs before compaction.

One slot, BF16 KV and MTP head, prefix cache off, ignored EOS. The driver alternated plain and speculative public streams in one session. All 294 calls repeated within mode and prompt; the verifier ran eagerly without recovery. Different prompts account for the spread in speculative rates: code averaged 74.05 tok/s versus 66.14 for Japanese. Within each natural prompt the largest decode standard deviation divided by median was below 3%. The [separate prefill check](../2026-12-20-gfx1151-release/finite.py) found finite logits. No tracked allocations remained after close.
