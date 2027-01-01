# Qwen4-35B-A3B on the Radeon 8060S: hipEngine and llama.cpp HIP

At 16 simultaneous requests on mixed prompts, hipEngine delivered 145.28 tok/s with DFlash2. llama.cpp did better without drafting: 81.52 tok/s versus 57.42 with DFlash2. Even with drafting off on both servers, hipEngine delivered 135.60 tok/s.

[All three rounds](measurements.json) include prose, code, edits and the mixed workload, plus commands, model hashes and host details. The [Year in Review](../../../audit/2026-YIR.md#concurrent-requests) uses the higher three-round median for each engine at each request count, not the fastest individual run. That choice describes measured throughput, not automatic switching between modes.

## Mixed prompts

Aggregate output in tok/s. The last three columns show hipEngine / llama.cpp for the higher-throughput mode of each. They give the median generation rate per answer, time to first text, and longest gap between chunks per answer. Each is the median of the three run medians.

| In flight | hipEngine plain | hipEngine DFlash2 | llama.cpp plain | llama.cpp DFlash2 | Per answer (tok/s) | First text (s) | Longest gap (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 53.58 | 96.00 | 33.24 | 41.63 | 112.44 / 53.16 | 0.341 / 0.714 | 0.061 / 0.052 |
| 2 | 68.75 | 104.87 | 33.77 | 44.55 | 76.45 / 24.90 | 0.394 / 0.368 | 0.243 / 0.269 |
| 3 | 95.09 | 111.42 | 39.31 | 40.34 | 47.96 / 19.22 | 0.402 / 1.029 | 0.365 / 0.426 |
| 4 | 96.62 | 115.08 | 49.68 | 44.90 | 26.38 / 13.26 | 0.407 / 0.650 | 0.462 / 1.490 |
| 5 | 100.15 | 121.89 | 43.71 | 48.83 | 22.78 / 10.07 | 0.386 / 1.365 | 0.484 / 1.570 |
| 6 | 105.84 | 121.62 | 46.16 | 40.96 | 20.78 / 8.90 | 0.346 / 0.987 | 0.499 / 1.534 |
| 7 | 117.53 | 125.82 | 53.44 | 51.89 | 17.65 / 7.85 | 0.529 / 1.009 | 0.505 / 1.540 |
| 8 | 115.29 | 126.05 | 51.50 | 47.95 | 14.82 / 7.49 | 0.497 / 0.659 | 0.518 / 1.538 |
| 16 | 135.60 | 145.28 | 81.52 | 57.42 | 9.07 / 5.63 | 0.620 / 1.167 | 0.619 / 1.587 |

The same [prompt sequence](../../prompts/load-v1.json) cycles through prose, code, edits and documents. Faster servers reach more prompts in a fixed window, so the exact mix differs. With few long prompts, rates can vary substantially: at two requests llama.cpp with DFlash2 ranged from 38.98 to 50.44 tok/s. Across all workloads, 36 of 144 configurations had a sample standard deviation above 5% of the median. Don't infer a reliable switch point from small differences. At 16 mixed requests the selected modes ranged from 143.54 to 148.43 and 80.64 to 82.31 tok/s, respectively.

## Measurement

- December 31, 2026 UTC. Ryzen AI Max+ 395, `gfx1151`, TheRock 10.2.0. Clean hipEngine `f0f1e5344` and [llama.cpp `08bf0f465`](https://github.com/ggml-org/llama.cpp/commit/08bf0f46550c84abdc97bd94e34c944899a69e69) HIP Release with graphs on and VMM off. One server at a time. Round two reversed the server order. AC and platform profile stayed unchanged; the TuneD daemon was unavailable.
- Same `UD-Q4_K_XL` shards, 16 slots, 8,192 tokens per slot, no prompt cache, engine defaults for KV storage, greedy chat with thinking off. Both used the same Q8_0 DFlash2 file when drafting. llama.cpp used a maximum of seven draft tokens. Its logs confirmed acceptance, which its HTTP usage omitted. hipEngine disabled drafting per request for the plain runs.
- [`scripts/load_bench.py`](../../../scripts/load_bench.py) warmed each width with a 32-token wave. Each timed window opened after all initial requests had answered and lasted the greater of 12 seconds or 3 seconds per concurrent request. The client kept the load steady and drained outstanding answers. It apportioned server-reported token counts at window boundaries by the fraction of streamed characters received inside the window. Per-answer generation excludes the wait for first text.
- All 7,603 recorded answers reached 192 tokens with nonempty text. Each server answered the repeated arithmetic check correctly. This measures HTTP serving, not equivalent output quality or identical greedy sequences. The servers did not expose logits or a common kernel manifest.
