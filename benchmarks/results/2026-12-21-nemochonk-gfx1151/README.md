# NemoChonk Nano 95B-A7B v0.10.1 refresh — Radeon 8060S

[Release workload results](../2026-12-21-nemochonk-gfx1151-release.json) ·
[Prefill and MTP bench](../2026-12-21-nemochonk-gfx1151-bench.json) ·
[Production quality gate](../2026-12-21-nemochonk-quality-gate-v0101.json)

Measured on Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), ROCm 10.2.0,
pinned snapshot `mistralai/NemoChonk-Nano-95B-A7B-Preview`
(`9cd610c3f4de49ebdaed5ca745acee74757713d6`), commit `42ea8031c`.
The default production path is the W8 dense trunk + checkpoint FP8 indexer/KV +
native MXFP4 routed experts.

## Release workload (512 input / 129 output)

The [release timing script](../2026-12-20-gfx1151-release/halo.py) was run
unchanged for `nemo`: one request, 4,096 context, prefix cache off, four
categories (`code`, `general_en`, `general_ja`, `mixed_ja_en`), one warmup and
three measured visits per category, greedy 129 outputs with EOS ignored.
Prefill includes the first output; the median is over the 12 measured rates.

| Metric | v0.10.0 (`02c87b724`) | v0.10.1 (`42ea8031c`) | Change |
| --- | ---: | ---: | ---: |
| Prefill tok/s | 897.2 | **1378.3** | +53.6% |
| Decode tok/s | 27.8 | **44.6** | +60.6% |

## Prefill, AR and MTP bench

`scripts/nemochonk_bench.py --context-length 16384 --prefill-lengths
512,4096,16384 --decode-tokens 24 --mtp-depths 1,2,3 --mtp-adaptive --repeats 3`
on the same snapshot, prompt `"The capital of France is"`, median of three runs.

| Workload | Rate |
| --- | ---: |
| Prefill 512 / 4096 / 16384 | **1730.8 / 2378.4 / 2363.9 tok/s** |
| AR decode (24 tokens) | **47.15 tok/s** |
| MTP depth 1 / 2 / 3 | **61.16 / 62.19 / 61.14 tok/s** |
| MTP adaptive | **61.90 tok/s** |

All MTP arms matched the AR token IDs. The earlier v0.10.0 24-token adaptive
result was 32.9 tok/s (+87.9%).

## Quality gate

`scripts/nemochonk_quality_gate.py --model /models/NemoChonk-Nano-95B-A7B-Preview`
passed on clean tree `42ea8031c`:

- ΔNLL +0.00393 nats/token over 3267 gold tokens (limit +0.005);
- category ΔNLL: code -0.00216, general_en +0.00548, general_ja +0.01280,
  long_retrieval -0.02036, mixed_ja_en +0.01228 (category limit +0.02);
- retrieval 16/16 on both arms; determinism and finite checks pass;
- structured-output/tool-schema probes pass.

An 8-element wide read/write vectorization (`82372e11f`) was reverted before
this run: it changed the RMSNorm reduction order and failed the mixed_ja_en
category at ΔNLL +0.02757. The reverted tree restores the passing arithmetic.

## Changes included

- Load-time Q4/Q5/Q6 G32 packing for the dense trunk and Q8 G32 router gate.
- Packed dense prefill tile products with double-buffered LDS and 128-row tiles.
- Sorted MXFP4 panel MoE kernels (BN384, activation LUT, strip-major W1/W2),
  panel index scoring and radix top-k, pre-decoded FP8 KV WMMA attention, and
  sparse-attention Q fragment hoist.
- Single-request prefill chunk raised to 16,384 tokens.
- Exact Q5 G32 target screen, Q4 MTP draft head, 3-8 token expert dedup,
  lossless suffix lookup drafting, and faster MTP verification.
- Reverted neutral/slower probes: 2-token MoE dedup and GDP rowsplit LANES=4.

## Reproduce

From a clean checkout at `42ea8031c` with ROCm 10.2.0 and the pinned snapshot:

```bash
PYTHONPATH=. python3 benchmarks/results/2026-12-20-gfx1151-release/halo.py \
  nemo /models/NemoChonk-Nano-95B-A7B-Preview /tmp/nemo-release.json

PYTHONPATH=. python3 scripts/nemochonk_bench.py --context-length 16384 \
  --prefill-lengths 512,4096,16384 --decode-tokens 24 \
  --mtp-depths 1,2,3 --mtp-adaptive --repeats 3 --output /tmp/nemo-bench.json

PYTHONPATH=. python3 scripts/nemochonk_quality_gate.py \
  --model /models/NemoChonk-Nano-95B-A7B-Preview --output /tmp/nemo-gate.json
```

The artifact JSON files carry host, compiler, model fingerprint, commit,
command and clean-tree provenance.
