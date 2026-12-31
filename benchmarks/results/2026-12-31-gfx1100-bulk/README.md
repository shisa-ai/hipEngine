# Ornith 1.5 35B-A3B Q4_K_M on the W7900

These [plain and MTP measurements](rates.json) at `3fc7f23e79` replace the
[earlier Ornith rows](../2026-12-31-gfx1100-release/README.md). Short BF16 MoE
verification now uses bulk attention by default. Long contexts and INT8 KV
still use native attention.

On `epyc` with ROCm 10.2.0, run from a clean checkout with Loom installed:

```sh
out=$(mktemp -d)
python scripts/release_bench.py --output "$out" --only ornith ornith-mtp
python scripts/release_bench_report.py "$out" --only ornith ornith-mtp --output "$out/rates.json"
```

Each of four prompts has 512 tokens. The first output token counts toward
prefill, followed by 128 decode steps. Report the median after one warmup
and three measured requests per prompt, with one active request and prefix
caching off. The [raw timings and hashes](rates.json) show that the spread
in MTP decode rates comes from differences between prompts: English was
slowest and Japanese fastest. All outputs matched the earlier plain run.

| Mode | Prefill (tok/s) | Decode (tok/s) | Request (s) |
| --- | ---: | ---: | ---: |
| Plain | 2093.3 | 91.5 | 1.644 |
| MTP | 1819.2 | 115.3 | 1.396 |
