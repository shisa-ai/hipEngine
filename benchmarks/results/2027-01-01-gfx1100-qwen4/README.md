# Qwen4-35B-A3B on the Radeon Pro W7900

These [measurements](rates.json) at `9c738dfdc3` replace the [December 31 Qwen4 rows](../2026-12-31-gfx1100-release/README.md). The Q8_0 multi-token prediction (MTP) head now batches prompt key and value projections. For a single request, the W7900 scheduler chooses two or three drafts based on how many the target accepted.

| Quant | Mode | Prefill (tok/s) | Decode (tok/s) | Request (s) |
| --- | --- | ---: | ---: | ---: |
| `UD-Q4_K_XL` | Plain | 4,129.8 | 113.4 | 1.257 |
| `UD-Q4_K_XL` | MTP | 3,735.8 | 143.2 | 1.038 |
| `UD-IQ3_XXS` | Plain | 3,431.5 | 123.3 | 1.192 |
| `UD-IQ3_XXS` | MTP | 3,164.8 | 140.9 | 1.072 |

Each row reports medians across four 512-token prompts, with one warmup and three measured requests per prompt. The first generated token counts toward prefill, followed by 128 greedy decode steps. The production profile used one request at a time, a 4,096-token context and no prefix cache.

The runs recorded `af102907f6`, the commit that a rebase onto `f0f1e53446` turned into `9c738dfdc3`. That rebase added only an audit document.

The first measured code prompt took longer to prefill than the next two in both MTP rows and in plain IQ3. The table includes those runs. Each configuration reproduced its own outputs. Compared with December 31, the weights and prompts matched, as did plain outputs. Drafted outputs changed on all four Q4 prompts and two IQ3 prompts. These are separate runs, not a quality comparison.

A [second run](confirmation.json) at the same commit with the compiled kernels cached reproduced all 48 measured output hashes. MTP prefill and decode medians were within 1% of the first run on both quants. Plain Q4 prefill varied most, at 3,956.9 tok/s (4.2% lower). The table and registry use the first run throughout.

The [paired scheduling experiment](../../experiments/2027-01-01-qwen4-w7900-depth-DuzOT4vn5p1a.md) also covers longer inputs and six held-out prompts. On the held-out set, median Q4 decode fell from 151.2 to 141.0 tok/s while total request time was nearly unchanged.

## Reproduce

On `epyc`, use a clean checkout with [ROCm 10.2.0 and Loom](../../../docs/reference/THEROCK.md#w7900-release-benchmarks-on-rocm-102):

```sh
out=$(mktemp -d)
set -- q4 q4-mtp q4_UD-IQ3_XXS q4_UD-IQ3_XXS-mtp
python scripts/release_bench.py --output "$out" --only "$@"
python scripts/release_bench_report.py "$out" --output "$out/rates.json" --only "$@"
```
