---
status: current
owns: Qwen4-35B-A3B model support: the GGUF contract, what runs on gfx1151, comparison with llama.cpp, and the open gaps.
---
# Qwen4-35B-A3B on hipEngine

Qwen4-35B-A3B text generation runs through `hipengine.LLM` and `hipengine serve`
on `hip_gfx1151` and `hip_gfx1100`. The default `production` profile uses the
same prefill routes as `fast` on both backends. On `hip_gfx1100`, production
also keeps its dedicated Q5_K verifier and MTP scheduling choices.

Qwen4 shares the `qwen4exp` GGUF architecture with Qwen3.8-Flash-Next at a
second declared geometry (40 layers, hidden size 2048, 256 experts with 8
routed, 32 gated-delta value heads). The loader matches a header against the
declared geometries, and the same residency planner and runner serve both.

## Artifact

Unsloth `UD-Q4_K_XL` from `unsloth/Qwen4-35B-A3B-GGUF` (revision `baa46a43`):

- shard 1: every weight except the n-gram table; merged tensors
  (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`); Q4_K / Q5_K gate and
  up experts, Q6_K / Q5_K down experts, Q8_0 dense weights, IQ4_NL token
  embedding, Q6_K output head
- shard 2: the n-gram table only (`per_layer_token_embd.weight`, IQ4_NL)
- optional: a Q8 MTP head and a BF16 vision encoder

Auto selection resolves this artifact to the plan key
`gguf_qwen4_35b_a3b_ud_q4_k_xl` from its geometry (the hidden size of
`token_embd.weight`), not from a tensor-inventory digest. Another Qwen4-35B-A3B
quantization gets the same plans; the routes' dispatch guards decide which
tensor types they cover.

## What was exercised

Measured on an AMD Radeon 8060S (gfx1151, Strix Halo) with 120 GiB of unified
memory.

- `hipengine.LLM(...).generate()`, greedy, 14 raw prompts (prose, code, CJK,
  one 223-token prompt) of 64 tokens each: 896 tokens, identical with no
  profile requested and with `execution_profile="strict"`.
- `hipengine serve`: `/v1/chat/completions` with the artifact's embedded chat
  template, with `reasoning_effort` low, high, and off. Startup took 8.4 s
  (7.1 s of it resident preparation) and the server held 27.4 GiB at a
  4,096-token context.

## Arithmetic

Strict is the reference. It uses exact grouped Q5_K/Q6_K expert projections,
exact sparse attention on eligible 256-token pages in prefill, and ordered
sparse attention in request-owned single-sequence decode. The shared serving
batch has its own decode attention path.

Production uses routed F16 experts, the F16 router, wide Q8 projections and
row-split recurrence. The 16-head dense and sparse attention kernels use WMMA
when the current chunk has at least 512 rows and the mask fits. Short chunks
keep the reference path. The BF16 per-layer embedding and indexer projections
use F16 WMMA for 512–4,096 rows at input width 2,048 and output widths 128,
512, 2,048 or 8,192. The general dense projection stays F32: changing it to
F16 missed the mixed Japanese/English quality limit.

The following measurements predate the wide attention and projection
promotion. Measured 2026-12-11 on the 8060S
(canonical AR fixture, compact capture, three measured runs per case and one
warmup; production columns from the same-session A/B):

| Case | Strict prefill tok/s | Production prefill tok/s | Strict decode tok/s | Production decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| code, 512 | 506 | 1,746 | 45.2 | 46.9 |
| general_en, 1,024 | 505 | 1,852 | 42.6 | 44.3 |
| code, 4,096 | 480 | 1,772 | 44.1 | 46.3 |
| mixed_ja_en, 4,096 | 488 | 1,775 | 44.1 | 46.3 |

That earlier production plan passed the model-quality gate
(`scripts/quality_gate.py`,
`benchmarks/results/2026-12-11-gfx1151-qwen4-35b-quality-gate-dense-f16.json`):
mean ΔNLL +0.0009 nats/token, retrieval 16/16, two repeats bit-identical, and
the largest category is mixed_ja_en +0.0185 against the 0.02 limit. Rolling
back the GDN rowsplit prefill instead also passes the gate but costs about 62%
of prefill, so the production plan keeps it. `batch_invariant` has no plan and
is refused.

Passing `quant="gguf_ud_q4_k_xl"` (the Qwen3.8-Flash-Next layout) for a Qwen4
file is refused: that plan was certified on another geometry's shapes.

## Comparison with llama.cpp

Reference: llama.cpp `59b716523` on CPU, same GGUF shards. Teacher-forced
log-probabilities over each engine's greedy continuation of the same 14
prompts, with Qwen3.8-Flash-Next as the control:

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- |
| Positions | 896 | 869 |
| Top-1 agreement | 95.4% | 96.3% |
| Median / mean abs. log-probability difference | 0.0075 / 0.061 | 0.0018 / 0.043 |
| Positions where llama.cpp's top-1 leads hipEngine's by over 0.3 | 16 (1.8%) | 13 (1.5%) |

The two models show the same profile, so the differences are a property of the
engine pairing rather than of the Qwen4 support. The remaining gap is not
diagnosed. For three chat-formatted prompts (effort low, high, off), the greedy
continuation text is the same in both engines up to the end-of-turn token.

The [Radeon 8060S throughput comparison](../../benchmarks/README.md#qwen4-35b-a3b-ud-q4_k_xl--radeon-8060s-desktop) measures the strict path against llama.cpp HIP on the same shards. The timings are diagnostic; the runs did not establish cross-engine output equivalence. The current same-host engine set (Ciru, Loom, Gufo, Crucible, Halogen, FastAsFuck, libosmos, llama.cpp) and the speed plan are in the [Qwen4 campaign](../campaigns/QWEN4-35B-A3B-CAMPAIGN.md).

## Open gaps

- MTP: the sidecar contract, provider registration, and end-to-end generation
  are ported (block 40, merged hyper-connection down/inject rows split at 256).
  The 10-prompt economics measures 0.90x AR overall (code 1.15x, general_ja
  0.68x) with 53.6% acceptance; the Q8 draft is the cost. MTP stays opt-in; a
  Q4 sidecar matching the target's expert quant and the model-quality gate are
  the next steps. Plain decoding is unaffected.
- Vision: the mmproj was not exercised.
- The wide projection promotion on `hip_gfx1100` has registry coverage here;
  the 8060S measurements do not establish W7900 performance.
- Concurrency: the C2/C4/C8/C16 wave has not been measured.
